"""Agent 5 playbook: what a BG/L message family means and what an operator does about it.

Written from the MEANING of the messages (Blue Gene/L: compute nodes run the CNK kernel and the job runtime "rts"; I/O nodes
run "ciod", which forwards file and socket I/O for compute nodes; the service node controls hardware over the IDO/JTAG control
network; midplanes are joined by link cards; the parallel file system is Lustre). NOT learned from labels: Agent 5 never reads
labels. evaluation/evaluate_recommendations.py grades the categories against BGL's alert tags afterwards.

Matching is on Agent 1 template text (with <*>). The FIRST category whose pattern matches wins, so order matters:
interconnect comes before memory_cpu because "external input interrupt ... uncorrectable torus error" is a network fault.
DUMP is Agent 3's group of numbers-only register dumps; DUMP_PATTERNS are the state lines a node prints while crashing.
{placeholders} in actions are filled with facts of the incident (see recommend.FIELDS).
"""
from __future__ import annotations

import re

SYSADMIN, JOB_OWNER, STORAGE, FACILITIES = "system administrators", "job owner / scheduler", "storage administrators", "facilities + system administrators"

PLAYBOOK = [
    {"id": "power_thermal", "title": "Power or cooling fault", "owner": FACILITIES,
     "patterns": [r"Temperature Over Limit", r"FanModule", r"fan speed", r"power module", r"Power deactivated",
                  r"Power Good signal", r"PGOOD"],
     "means": "the service network reports a temperature, fan or power-supply problem on a card",
     "cause": "environmental / hardware: overheating, a failed fan module or power module",
     "urgency": "hardware can be damaged; act before restarting jobs",
     "actions": ["Check temperature, fan and power-module status for {midplanes} in the service console.",
                 "Do not restart jobs on {racks} until the card reports normal.",
                 "Replace the failed fan / power module (service action) if the fault persists."]},
    {"id": "interconnect", "title": "Interconnect (torus / tree network) error", "owner": SYSADMIN,
     "patterns": [r"torus", r"tree network", r"tree header", r"Error receiving packet", r"external input interrupt"],
     "means": "packets on the torus or tree network between nodes were lost or corrupted",
     "cause": "a bad link, cable or link card between midplanes",
     "urgency": "multi-node jobs across these midplanes will hang or abort",
     "actions": ["Run link diagnostics on the torus / tree links of {midplanes}.",
                 "Check the link-card cables for {racks}.",
                 "Avoid scheduling large jobs across these midplanes until the links pass."]},
    {"id": "memory_cpu", "title": "Node hardware fault (memory / CPU)", "owner": SYSADMIN,
     "patterns": [r"machine check", r"parity error", r"TLB error", r"data storage interrupt", r"instruction storage",
                  r"\bddr:", r"bit steering", r"L3 major internal", r"L3 .*error", r"floating point unavailable",
                  r"program interrupt", r"correctable error"],
     "means": "a compute node's CPU or memory raised a hardware exception (machine check, parity, TLB / storage interrupt)",
     "cause": "failing node hardware (DRAM / cache) or, for TLB / storage interrupts, a job touching bad memory addresses",
     "urgency": "jobs on these nodes keep failing until the nodes are drained",
     "actions": ["Check whether the same nodes repeat: {top_nodes}.",
                 "Drain those nodes from the job scheduler so no new jobs land there.",
                 "Run hardware diagnostics on the node cards in {midplanes}.",
                 "Replace the node card if the errors come back after diagnostics."]},
    {"id": "filesystem", "title": "Parallel file system (Lustre) unavailable", "owner": STORAGE,
     "patterns": [r"Lustre mount FAILED", r"unable to mount filesystem", r"chdir\(.*\) failed: Input/output error"],
     "means": "I/O nodes could not mount or read the Lustre file system",
     "cause": "Lustre servers (MDS / OSS) down or unreachable from the I/O nodes",
     "urgency": "every job that needs that file system fails until it is back",
     "actions": ["Check the Lustre servers and the network path from the I/O nodes of {racks}.",
                 "Remount the file system on the affected I/O nodes once the servers answer.",
                 "Hold job submissions that use this file system until mounts succeed."]},
    {"id": "control_network", "title": "Control / service network fault", "owner": SYSADMIN,
     "patterns": [r"MailboxMonitor", r"lib_ido_error", r"idoproxy", r"IDO_PKT_TIMEOUT", r"Microloader", r"ScomError",
                  r"MidplaneSwitchController", r"mmcs_server", r"ciodb exited", r"monitor caught", r"JTAG",
                  r"While inserting monitor info", r"ddrSize ==", r"VALIDATE_LOAD_IMAGE"],
     "means": "the service node lost its control connection (IDO / JTAG) to hardware or a link card, or a control daemon exited",
     "cause": "service-node daemon (idoproxy / mmcs / ciodb) or control-network trouble, often during resets or maintenance",
     "urgency": "the machine cannot be monitored or booted reliably on these midplanes",
     "actions": ["Check the idoproxy / mmcs_server / ciodb daemons on the service node.",
                 "Check control-network links to {midplanes}; hardware named in the lines: {hardware}.",
                 "Confirm whether a reset or maintenance was running at {start}."]},
    {"id": "ethernet", "title": "I/O node Ethernet link down", "owner": SYSADMIN,
     "patterns": [r"no ethernet link", r"ethernet arl"],
     "means": "an I/O node lost its Ethernet link to the functional network",
     "cause": "cable, switch port or I/O-node network hardware",
     "urgency": "compute nodes behind this I/O node lose file and socket I/O",
     "actions": ["Check the Ethernet cable and switch port of the I/O nodes {top_nodes}.",
                 "Reset the link / I/O node if the cable and port look fine."]},
    {"id": "job_config", "title": "Job launch / configuration error", "owner": JOB_OWNER,
     "patterns": [r"Error creating node map", r"Error loading", r"not a CNK program image", r"invalid or missing program",
                  r"LOGIN chdir\(.*\) failed: No such file"],
     "means": "ciod could not start the job: node-map file, program image or directory missing or unusable",
     "cause": "user or job-script error, not hardware",
     "urgency": "only this job is affected; hardware is fine",
     "actions": ["Notify the job owner: the job's input (map file / program image / directory) is missing or invalid.",
                 "Check the scheduler for the same job being resubmitted on {racks}.",
                 "No hardware action needed unless another category appears in this incident."]},
    {"id": "io_node_comm", "title": "Compute <-> I/O node communication lost", "owner": JOB_OWNER,
     "patterns": [r"ciod: Error reading message prefix", r"ciod: failed to read message prefix", r"CioStream"],
     "means": "ciod on the I/O node lost its socket to a compute-node job (usually the job or node died first)",
     "cause": "a crashed job or compute node (look for a job-abort or hardware thread), or an I/O-node problem",
     "urgency": "the job on these nodes is gone; find the first failure to know why",
     "actions": ["Look at what failed first (origin: {origin}) and at the other threads of this incident.",
                 "Check the I/O nodes {top_nodes} (ciod running, memory, network).",
                 "Restart the affected jobs once the cause is clear."]},
    {"id": "job_abort", "title": "Job runtime abort on compute nodes", "owner": JOB_OWNER,
     "patterns": [r"rts panic", r"rts: kernel terminated", r"rts assertion failed", r"bad message header", r"rts internal error"],
     "means": "the compute-node kernel (CNK) runtime stopped the job",
     "cause": "an application crash, or a hardware fault underneath (check for memory / CPU threads in the same incident)",
     "urgency": "the job is lost; repeats on the same nodes point to hardware",
     "actions": ["Check the job's exit reason and inform the job owner.",
                 "If the same nodes abort again ({top_nodes}), treat it as a hardware fault and drain them.",
                 "Keep the crash lines of this incident for the vendor if it repeats."]},
    {"id": "kernel_crash", "title": "Node kernel crash", "owner": SYSADMIN,
     "patterns": [r"kernel panic"],
     "means": "a node's kernel crashed",
     "cause": "software bug or hardware fault on the node",
     "urgency": "the node is down until rebooted",
     "actions": ["Collect the crash output of {top_nodes}.",
                 "Reboot the node and run diagnostics before returning it to the scheduler."]},
]

# Lines a compute node prints while it crashes (register, FPU and cache-config state): context, not a cause.
DUMP_PATTERNS = [r"^invalid <\*>$", r"^enable <\*> exceptions", r"^invalid operation exception", r"^disable speculative access",
                 r"^close EDRAM pages", r"^size of scratchpad portion of L3", r"^disable all access to cache directory",
                 r"^round toward", r"machine state register", r"^,? ?m?ax=<\*>$"]

DUMP_CATEGORY = {"id": "crash_dump", "title": "Register / crash dump", "owner": SYSADMIN,
                 "means": "register and CPU state printed by a node while it crashed",
                 "cause": "a side effect of another failure in the same incident",
                 "urgency": "attach to the investigation; not a cause on its own",
                 "actions": ["Attach the crash-state lines (first: {first_log_id}) to the investigation of the incident."]}

FALLBACK = {"id": "unknown", "title": "Unrecognised error pattern", "owner": "operator triage",
            "means": "error messages this playbook does not cover",
            "cause": "unknown",
            "urgency": "triage manually",
            "actions": ["Read the first lines of the incident (first log line: {first_log_id}) and classify them.",
                        "Add the pattern to the playbook once classified."]}

NO_THREADS = {"id": "no_threads", "title": "Only new / rare messages, no suspicious error", "owner": "operator triage",
              "means": "Agent 2 flagged new or rare templates, but no suspicious error line",
              "cause": "unknown; often a configuration change or a new software version",
              "urgency": "low; check whether the new messages are expected",
              "actions": ["Check whether a change (software, configuration, maintenance) happened on {racks} at {start}."]}

_COMPILED = [(c, [re.compile(p, re.I) for p in c["patterns"]]) for c in PLAYBOOK]
_DUMP = [re.compile(p, re.I) for p in DUMP_PATTERNS]
BY_ID = {c["id"]: c for c in PLAYBOOK + [DUMP_CATEGORY, FALLBACK, NO_THREADS]}
CAUSES = [c["id"] for c in PLAYBOOK]          # categories that can be an incident's main category


def categorize(template_id: str, text: str) -> dict:
    if template_id == "DUMP":
        return DUMP_CATEGORY
    for c, rx in _COMPILED:
        if any(r.search(text or "") for r in rx):
            return c
    if any(r.search((text or "").strip()) for r in _DUMP):
        return DUMP_CATEGORY
    return FALLBACK
