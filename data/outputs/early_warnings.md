# Early warnings with evidence (test period, Agent 2 never saw labels)

- Failure moments in test: **145**
- Warned 1-120 min **before** the failure started: **51 (35.2%)**, 31 on the same rack
- Median lead: **67.0 min** (note: random alerts get a similar lead, so we don't sell the lead time, we sell the hit rate)
- Signal that fired: {'susp_errors': 50, 'rare_templates': 1}

## Example 1: APPSEV failure on R03, R04, R05, R06 at 2005-11-30 15:06:56.346385+00:00
- **Warning**: serious alert on R50 at 2005-11-30 13:10:00+00:00, **116.9 min before**
- **Why**: susp_errors was 1 vs normal 0 (z = 4.0)
- **Top templates**: `idoproxy communication failure: socket closed` x1
- **Evidence log lines**:
    - L-4316271 2005-11-30 13:06:34.114498 R50-M1-NC-I:J18-U11 FATAL: idoproxy communication failure: socket closed

## Example 2: APPSEV failure on R00, R01, R02, R03 at 2005-11-27 00:39:50.627021+00:00
- **Warning**: serious alert on R00 at 2005-11-26 22:45:00+00:00, **114.8 min before**
- **Why**: susp_errors was 16 vs normal 0 (z = 64.0)
- **Top templates**: `ciod: Received signal 15, code=0, errno=0, address=0x000001f2` x16; `ciod: Error reading message prefix on CioStream socket to 172.16.96.116:46692, L` x16; `CE sym 18, at 0x014a4f20, mask 0x80` x6
- **Evidence log lines**:
    - L-4293175 2005-11-26 22:42:14.065645 R00-M1-N8-I:J18-U11 FATAL: ciod: Error reading message prefix on CioStream socket to 172.16.96.116:46703, Link has been severed
    - L-4293177 2005-11-26 22:42:14.386135 R00-M1-N8-I:J18-U01 FATAL: ciod: Error reading message prefix on CioStream socket to 172.16.96.116:46702, Link has been severed
    - L-4293183 2005-11-26 22:42:15.635707 R00-M1-N0-I:J18-U11 FATAL: ciod: Error reading message prefix on CioStream socket to 172.16.96.116:46707, Link has been severed
    - L-4293185 2005-11-26 22:42:15.944426 R00-M1-N0-I:J18-U01 FATAL: ciod: Error reading message prefix on CioStream socket to 172.16.96.116:46706, Link has been severed
    - L-4293186 2005-11-26 22:42:16.086069 R00-M1-N4-I:J18-U11 FATAL: ciod: Error reading message prefix on CioStream socket to 172.16.96.116:46701, Link has been severed

## Example 3: APPSEV failure on R00, R01, R02, R03 at 2005-12-03 15:01:12.086435+00:00
- **Warning**: serious alert on R47 at 2005-12-03 13:10:00+00:00, **111.2 min before**
- **Why**: susp_errors was 8 vs normal 0 (z = 32.0)
- **Top templates**: `Lustre mount FAILED : bglio629 : block_id : location` x8
- **Evidence log lines**:
    - L-4599069 2005-12-03 13:08:59.197183 R47-M1-N0-I:J18-U01 FATAL: Lustre mount FAILED : bglio630 : block_id : location
    - L-4599070 2005-12-03 13:08:59.332545 R47-M1-N8-I:J18-U11 FATAL: Lustre mount FAILED : bglio637 : block_id : location
    - L-4599071 2005-12-03 13:08:59.498772 R47-M1-N0-I:J18-U11 FATAL: Lustre mount FAILED : bglio629 : block_id : location
    - L-4599072 2005-12-03 13:09:01.170501 R47-M1-N4-I:J18-U01 FATAL: Lustre mount FAILED : bglio632 : block_id : location
    - L-4599073 2005-12-03 13:09:01.405366 R47-M1-NC-I:J18-U11 FATAL: Lustre mount FAILED : bglio639 : block_id : location

## Example 4: APPSEV failure on R00, R01, R02, R03 at 2005-12-18 20:30:59.803976+00:00
- **Warning**: serious alert on R62 at 2005-12-18 18:45:00+00:00, **106.0 min before**
- **Why**: susp_errors was 97 vs normal 0 (z = 388.0)
- **Top templates**: `fpr14=0xffffffff ffffffff ffffffff ffffffff` x18; `fpr0=0xf7b9a788 0001827f 3f6a8c91 3ec756aa` x14; `r00=0x00000001 r01=0x1ffa9410 r02=0x1eeeeeee r03=0x000006f8` x8
- **Evidence log lines**:
    - L-4694194 2005-12-18 18:41:50.924244 R62-M1-NA-C:J14-U01 FATAL: Machine Check Status Register: 0x81000000
    - L-4694204 2005-12-18 18:41:52.266162 R62-M1-NA-C:J14-U01 FATAL: Machine State Register: 0x0002f900
    - L-4694217 2005-12-18 18:41:54.045390 R62-M1-NA-C:J14-U01 FATAL: Core Configuration Register 0: 0x00002000
    - L-4694226 2005-12-18 18:41:55.242254 R62-M1-NA-C:J14-U01 FATAL: General Purpose Registers:
    - L-4694227 2005-12-18 18:41:55.379511 R62-M1-NA-C:J14-U01 FATAL: r00=0x00000001 r01=0x1ffa9410 r02=0x1eeeeeee r03=0x000006f8

## Example 5: KERNMNTF failure on R00, R01, R02, R03 at 2005-11-17 17:55:31.041041+00:00
- **Warning**: serious alert on R00 at 2005-11-17 16:10:00+00:00, **105.5 min before**
- **Why**: susp_errors was 1 vs normal 0 (z = 4.0)
- **Top templates**: `idoproxy communication failure: socket closed` x1
- **Evidence log lines**:
    - L-4219597 2005-11-17 16:06:18.368783 R00-M0-NC-I:J18-U11 FATAL: idoproxy communication failure: socket closed
