# Agent 3 incident audit (test period)

121 test incidents. Below: 6 random ones and all 7 that matched no labelled failure.
For each, check: [ ] racks right  [ ] origin right (or truly simultaneous)  [ ] kind right  [ ] threads make sense

## Random sample

### INC-0391  2005-11-21T05:30:00Z → 2005-11-21T06:20:00Z (50.0 min)
- **Agent 3:** system/hardware, 2 racks (R40, R52), origin R52, 2 suspicious lines, 2 Agent 2 alerts
- **Threads:** `rts panic! - stopping execution` ×2 on 2 racks
- **Labels (auditor only):** 2 failure episode(s) nearby, categories ['KERNMC']
- **First raw lines:**
    - L-4235169 2005-11-21 05:33:06 R52-M0-N2-C:J13-U11 FATAL KERNEL: rts panic! - stopping execution
    - L-4235170 2005-11-21 06:17:53 R40-M1-ND-C:J15-U01 FATAL KERNEL: machine check interrupt
    - L-4235171 2005-11-21 06:17:53 R40-M1-ND-C:J15-U01 FATAL KERNEL: instruction address: 0x0016a6bc
    - L-4235172 2005-11-21 06:17:54 R40-M1-ND-C:J15-U01 FATAL KERNEL: machine check status register: 0x81000000
    - L-4235173 2005-11-21 06:17:54 R40-M1-ND-C:J15-U01 FATAL KERNEL: summary...........................1
    - L-4235174 2005-11-21 06:17:54 R40-M1-ND-C:J15-U01 FATAL KERNEL: instruction plb error.............0

### INC-0366  2005-11-14T02:30:00Z → 2005-11-14T02:35:00Z (5.0 min)
- **Agent 3:** system/hardware, 1 racks (R07), origin R07, 1 suspicious lines, 1 Agent 2 alerts
- **Threads:** `machine check interrupt (bit=<*>): <*> <*> <*> <*>` ×1 on 1 racks
- **Labels (auditor only):** 1 failure episode(s) nearby, categories ['KERNMC']
- **First raw lines:**
    - L-4195237 2005-11-14 02:31:22 R07-M1-N2-C:J17-U01 FATAL KERNEL: machine check interrupt (bit=0x06): L3 major internal error
    - L-4195238 2005-11-14 02:31:22 R07-M1-N2-C:J17-U01 FATAL KERNEL: instruction address: 0x0046851c
    - L-4195239 2005-11-14 02:31:22 R07-M1-N2-C:J17-U01 FATAL KERNEL: machine check status register: 0xa0000000
    - L-4195240 2005-11-14 02:31:23 R07-M1-N2-C:J17-U01 FATAL KERNEL: summary...........................1
    - L-4195241 2005-11-14 02:31:23 R07-M1-N2-C:J17-U01 FATAL KERNEL: instruction plb error.............0
    - L-4195242 2005-11-14 02:31:23 R07-M1-N2-C:J17-U01 FATAL KERNEL: data read plb error...............1

### INC-0400  2005-11-23T00:45:00Z → 2005-11-23T01:00:00Z (15.0 min)
- **Agent 3:** application/job, 2 racks (R05, R47), origin R47, 8 suspicious lines, 2 Agent 2 alerts
- **Threads:** `ciod: Error reading message prefix on CioStream socket to <*>, <*> <*>` ×7 on 1 racks; `idoproxy communication failure: BGLERR_IDO_PKT_TIMEOUT connection lost` ×1 on 1 racks
- **Labels (auditor only):** 2 failure episode(s) nearby, categories ['APPSEV', 'KERNCON']
- **First raw lines:**
    - L-4268866 2005-11-23 00:48:18 R47-M1-NC-I:J18-U11 FATAL KERNEL: idoproxy communication failure: BGLERR_IDO_PKT_TIMEOUT connection lost to node/link/servic
    - L-4268867 2005-11-23 00:48:19 R47-M1-N6 WARNING HARDWARE: PrepareForService shutting down Node card(mLctn(R47-M1-N6), mCardSernum(203231503833343000
    - L-4268868 2005-11-23 00:48:25 R47-M1-N4 WARNING HARDWARE: PrepareForService shutting down Node card(mLctn(R47-M1-N4), mCardSernum(203231503833343000
    - L-4268869 2005-11-23 00:48:31 R47-M1-N1 WARNING HARDWARE: PrepareForService shutting down Node card(mLctn(R47-M1-N1), mCardSernum(203231503833343000
    - L-4268870 2005-11-23 00:48:37 R47-M1-N8 WARNING HARDWARE: PrepareForService shutting down Node card(mLctn(R47-M1-N8), mCardSernum(203231503833343000
    - L-4268871 2005-11-23 00:48:43 R47-M1-N3 WARNING HARDWARE: PrepareForService shutting down Node card(mLctn(R47-M1-N3), mCardSernum(203231503833343000

### INC-0435  2005-12-03T15:00:00Z → 2005-12-03T16:00:00Z (60.0 min)
- **Agent 3:** application/job, 45 racks (R00, R01, R02, R03, R04, R05, R06, R07…), origin simultaneous on R35, R36, R47, R64, R65, 723 suspicious lines, 45 Agent 2 alerts
- **Threads:** `ciod: Error reading message prefix on CioStream socket to <*>, <*> <*>` ×588 on 37 racks; `ciod: Error reading message prefix after <*> on CioStream socket to <*` ×128 on 8 racks; `register / crash dump lines (numbers only)` ×3 on 1 racks; `instruction TLB error interrupt` ×1 on 1 racks; `Machine State Register: <*>` ×1 on 1 racks
- **Labels (auditor only):** 47 failure episode(s) nearby, categories ['APPSEV', 'MASABNORM']
- **First raw lines:**
    - L-4599160 2005-12-03 15:01:12 R65-M0-N4-I:J18-U11 FATAL APP: ciod: Error reading message prefix on CioStream socket to 172.16.96.116:41609, Link has be
    - L-4599161 2005-12-03 15:01:12 R65-M0-N4-I:J18-U01 FATAL APP: ciod: Error reading message prefix on CioStream socket to 172.16.96.116:41608, Link has be
    - L-4599162 2005-12-03 15:01:12 R65-M1-N4-I:J18-U11 FATAL APP: ciod: Error reading message prefix on CioStream socket to 172.16.96.116:41617, Link has be
    - L-4599163 2005-12-03 15:01:12 R65-M1-N4-I:J18-U01 FATAL APP: ciod: Error reading message prefix on CioStream socket to 172.16.96.116:41616, Link has be
    - L-4599164 2005-12-03 15:01:12 R47-M1-NC-I:J18-U11 FATAL APP: ciod: Error reading message prefix on CioStream socket to 172.16.96.116:51000, Link has be
    - L-4599165 2005-12-03 15:01:12 R64-M1-NC-I:J18-U11 FATAL APP: ciod: Error reading message prefix on CioStream socket to 172.16.96.116:41607, Link has be

### INC-0353  2005-11-07T20:25:00Z → 2005-11-07T20:55:00Z (30.0 min)
- **Agent 3:** system/hardware, 1 racks (R63), origin R63, 356 suspicious lines, 1 Agent 2 alerts
- **Threads:** `Temperature Over Limit on link card` ×353 on 1 racks; `No power module U58 found found on link card` ×3 on 1 racks
- **Labels (auditor only):** 1 failure episode(s) nearby, categories ['MONPOW']
- **First raw lines:**
    - L-4056676 2005-11-07 20:28:07 R63-M0-L2 FATAL MONITOR: No power module U58 found found on link card
    - L-4056677 2005-11-07 20:28:08 R63-M0-L2 FATAL MONITOR: Temperature Over Limit on link card
    - L-4056678 2005-11-07 20:28:55 R63-M0-L2 ERROR HARDWARE: LinkCard power module U58 is not accessible
    - L-4056679 2005-11-07 20:28:57 R63-M0-L2 FATAL MONITOR: No power module U58 found found on link card
    - L-4056680 2005-11-07 20:28:58 R63-M0-L2 FATAL MONITOR: Temperature Over Limit on link card
    - L-4056681 2005-11-07 20:28:59 R63-M0-L2 FATAL MONITOR: Temperature Over Limit on link card

### INC-0356  2005-11-08T20:55:00Z → 2005-11-08T21:45:00Z (50.0 min)
- **Agent 3:** system/hardware, 1 racks (R63), origin R63, 2048 suspicious lines, 1 Agent 2 alerts
- **Threads:** `rts: kernel terminated for reason <*>` ×1024 on 1 racks; `Error receiving packet on tree network, <*> <*> <*> <*> <*> <*> <*> (s` ×1024 on 1 racks
- **Labels (auditor only):** 2 failure episode(s) nearby, categories ['KERNTERM']
- **First raw lines:**
    - L-4101443 2005-11-08 20:58:58 R63-M0-N3-C:J09-U11 FATAL KERNEL: rts: kernel terminated for reason 1004
    - L-4101444 2005-11-08 20:58:58 R63-M0-N3-C:J15-U11 FATAL KERNEL: rts: kernel terminated for reason 1004
    - L-4101445 2005-11-08 20:58:58 R63-M0-N3-C:J11-U11 FATAL KERNEL: rts: kernel terminated for reason 1004
    - L-4101446 2005-11-08 20:58:59 R63-M0-N3-C:J13-U11 FATAL KERNEL: rts: kernel terminated for reason 1004
    - L-4101447 2005-11-08 20:58:59 R63-M0-N3-C:J17-U11 FATAL KERNEL: rts: kernel terminated for reason 1004
    - L-4101448 2005-11-08 20:58:59 R63-M0-N3-C:J05-U01 FATAL KERNEL: rts: kernel terminated for reason 1004

## Incidents with NO labelled failure nearby

### INC-0372  2005-11-15T18:05:00Z → 2005-11-15T18:10:00Z (5.0 min)
- **Agent 3:** system/hardware, 1 racks (R63), origin R63, 1 suspicious lines, 1 Agent 2 alerts
- **Threads:** `Temperature Over Limit on link card` ×1 on 1 racks
- **Labels (auditor only):** 0 failure episode(s) nearby
- **First raw lines:**
    - L-4207909 2005-11-15 18:07:25 R63-M0-L2 FATAL MONITOR: Temperature Over Limit on link card
    - L-4212838 2005-11-16 15:22:04 R63-M1-NC-I:J18-U11 INFO KERNEL: ciod: pollControlDescriptors: Detected the debugger died.
    - L-4212839 2005-11-16 15:22:05 R63-M1-NC-I:J18-U01 INFO KERNEL: ciod: pollControlDescriptors: Detected the debugger died.
    - L-4212840 2005-11-16 15:22:05 R63-M0-N0-I:J18-U11 INFO KERNEL: ciod: pollControlDescriptors: Detected the debugger died.
    - L-4212841 2005-11-16 15:22:05 R63-M0-N0-I:J18-U01 INFO KERNEL: ciod: pollControlDescriptors: Detected the debugger died.
    - L-4212842 2005-11-16 15:22:05 R63-M0-NC-I:J18-U11 INFO KERNEL: ciod: pollControlDescriptors: Detected the debugger died.

### INC-0381  2005-11-17T23:40:00Z → 2005-11-17T23:45:00Z (5.0 min)
- **Agent 3:** application/job, 1 racks (R42), origin R42, 8 suspicious lines, 1 Agent 2 alerts
- **Threads:** `ciod: Error creating node map from file <*> <*> <*> <*>` ×8 on 1 racks
- **Labels (auditor only):** 0 failure episode(s) nearby
- **First raw lines:**
    - L-4220135 2005-11-17 23:40:35 R42-M1-N8-I:J18-U11 FATAL APP: ciod: Error creating node map from file map.dat: Bad file descriptor
    - L-4220136 2005-11-17 23:40:36 R42-M1-N8-I:J18-U01 FATAL APP: ciod: Error creating node map from file map.dat: Bad file descriptor
    - L-4220137 2005-11-17 23:40:36 R42-M1-N0-I:J18-U11 FATAL APP: ciod: Error creating node map from file map.dat: Bad file descriptor
    - L-4220138 2005-11-17 23:40:36 R42-M1-N0-I:J18-U01 FATAL APP: ciod: Error creating node map from file map.dat: Bad file descriptor
    - L-4220139 2005-11-17 23:40:36 R42-M1-NC-I:J18-U11 FATAL APP: ciod: Error creating node map from file map.dat: Bad file descriptor
    - L-4220140 2005-11-17 23:40:36 R42-M1-NC-I:J18-U01 FATAL APP: ciod: Error creating node map from file map.dat: Bad file descriptor

### INC-0386  2005-11-18T19:10:00Z → 2005-11-18T19:20:00Z (10.0 min)
- **Agent 3:** application/job, 64 racks (R00, R01, R02, R03, R04, R05, R06, R07…), origin R04, 1024 suspicious lines, 64 Agent 2 alerts
- **Threads:** `ciod: Error loading -mode VN: invalid or missing program image, No suc` ×1024 on 64 racks
- **Labels (auditor only):** 0 failure episode(s) nearby
- **First raw lines:**
    - L-4226936 2005-11-18 19:13:12 R04-M0-N0-I:J18-U11 FATAL APP: ciod: Error loading -mode VN: invalid or missing program image, No such file or directory
    - L-4226937 2005-11-18 19:13:12 R04-M0-N0-I:J18-U01 FATAL APP: ciod: Error loading -mode VN: invalid or missing program image, No such file or directory
    - L-4226938 2005-11-18 19:13:12 R04-M0-NC-I:J18-U11 FATAL APP: ciod: Error loading -mode VN: invalid or missing program image, No such file or directory
    - L-4226939 2005-11-18 19:13:12 R04-M0-NC-I:J18-U01 FATAL APP: ciod: Error loading -mode VN: invalid or missing program image, No such file or directory
    - L-4226940 2005-11-18 19:13:13 R04-M0-N4-I:J18-U11 FATAL APP: ciod: Error loading -mode VN: invalid or missing program image, No such file or directory
    - L-4226941 2005-11-18 19:13:13 R04-M0-N4-I:J18-U01 FATAL APP: ciod: Error loading -mode VN: invalid or missing program image, No such file or directory

### INC-0420  2005-11-29T18:00:00Z → 2005-11-29T18:15:00Z (15.0 min)
- **Agent 3:** application/job, 1 racks (R63), origin R63, 32 suspicious lines, 1 Agent 2 alerts
- **Threads:** `ciod: Error creating node map from file my_map.txt: No such file or di` ×24 on 1 racks; `ciod: Error creating node map from file <*> <*> <*> <*> <*>` ×8 on 1 racks
- **Labels (auditor only):** 0 failure episode(s) nearby
- **First raw lines:**
    - L-4304909 2005-11-29 18:03:21 R63-M0-N0-I:J18-U11 FATAL APP: ciod: Error creating node map from file my_map.txt: No such file or directory
    - L-4304910 2005-11-29 18:03:21 R63-M0-N0-I:J18-U01 INFO KERNEL: ciod: X coordinate 511 exceeds physical dimension 8 at line 2 of node map file my_map.txt
    - L-4304911 2005-11-29 18:03:21 R63-M0-N0-I:J18-U01 FATAL APP: ciod: Error creating node map from file my_map.txt: No such file or directory
    - L-4304912 2005-11-29 18:03:21 R63-M0-NC-I:J18-U11 INFO KERNEL: ciod: X coordinate 511 exceeds physical dimension 8 at line 2 of node map file my_map.txt
    - L-4304913 2005-11-29 18:03:22 R63-M0-NC-I:J18-U11 FATAL APP: ciod: Error creating node map from file my_map.txt: No such file or directory
    - L-4304914 2005-11-29 18:03:22 R63-M0-NC-I:J18-U01 INFO KERNEL: ciod: X coordinate 511 exceeds physical dimension 8 at line 2 of node map file my_map.txt

### INC-0427  2005-12-01T14:30:00Z → 2005-12-01T14:35:00Z (5.0 min)
- **Agent 3:** unknown, 2 racks (R17, R31), origin R17, 0 suspicious lines, 2 Agent 2 alerts
- **Threads:** 
- **Labels (auditor only):** 0 failure episode(s) nearby
- **First raw lines:**

### INC-0436  2005-12-03T19:30:00Z → 2005-12-03T19:35:00Z (5.0 min)
- **Agent 3:** unknown, 1 racks (R47), origin R47, 0 suspicious lines, 1 Agent 2 alerts
- **Threads:** 
- **Labels (auditor only):** 0 failure episode(s) nearby
- **First raw lines:**

### INC-0449  2005-12-07T16:05:00Z → 2005-12-07T16:15:00Z (10.0 min)
- **Agent 3:** application/job, 64 racks (R00, R01, R02, R03, R04, R05, R06, R07…), origin simultaneous on R35, R36, 1024 suspicious lines, 64 Agent 2 alerts
- **Threads:** `ciod: Error loading /p/gb1/light3/sppm_chkpt/sppm: not a CNK program i` ×1024 on 64 racks
- **Labels (auditor only):** 0 failure episode(s) nearby
- **First raw lines:**
    - L-4649423 2005-12-07 16:08:54 R35-M1-N0-I:J18-U11 FATAL APP: ciod: Error loading /p/gb1/light3/sppm_chkpt/sppm: not a CNK program image
    - L-4649424 2005-12-07 16:08:54 R35-M1-N0-I:J18-U01 FATAL APP: ciod: Error loading /p/gb1/light3/sppm_chkpt/sppm: not a CNK program image
    - L-4649425 2005-12-07 16:08:54 R36-M0-N8-I:J18-U11 FATAL APP: ciod: Error loading /p/gb1/light3/sppm_chkpt/sppm: not a CNK program image
    - L-4649426 2005-12-07 16:08:54 R36-M0-N8-I:J18-U01 FATAL APP: ciod: Error loading /p/gb1/light3/sppm_chkpt/sppm: not a CNK program image
    - L-4649427 2005-12-07 16:08:54 R36-M0-NC-I:J18-U11 FATAL APP: ciod: Error loading /p/gb1/light3/sppm_chkpt/sppm: not a CNK program image
    - L-4649428 2005-12-07 16:08:54 R36-M0-NC-I:J18-U01 FATAL APP: ciod: Error loading /p/gb1/light3/sppm_chkpt/sppm: not a CNK program image
