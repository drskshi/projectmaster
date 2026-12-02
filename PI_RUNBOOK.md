# Running the real pipeline on the Raspberry Pi: steps and screenshots

Take screenshots of the terminal showing each command and its output. Use the file names given, in this order.

## 1. Copy and install (`pi_01` to `pi_03`)

Laptop: `scp -r msc-interim-report/code pi@<PI_IP>:~/code`

```bash
ssh pi@<PI_IP>
cat /proc/device-tree/model; echo; grep PRETTY /etc/os-release; uname -a; free -h; vcgencmd measure_temp; vcgencmd get_throttled   # pi_01_system.png
cd ~/code && bash scripts/setup_pi.sh                                                                                              # pi_02_setup.png
. .venv/bin/activate && python -m unittest discover -s tests -v                                                                    # pi_03_tests.png
```

## 2. Testbed check (`pi_04`)

Pi `ip -br addr`, Kali `ip -br addr; ping -c 4 <PI_LAB_IP>`. Isolated switch, no Internet uplink. Screenshot `pi_04_network.png` (both terminals).

## 3. Benign captures (`pi_05` to `pi_07`)

Generate ordinary MQTT/Modbus/web traffic from Kali (Mosquitto publisher, pymodbus client, curl to a local page) while the Pi captures. Repeat for three sessions (two train, one validation) plus one benign test session.

```bash
bash scripts/capture_pcap.sh eth0 300 data/benign/session_01/capture.pcap     # pi_05_capture.png
zeek --version                                                                # pi_06_zeek.png
bash scripts/pcap_to_zeek.sh data/benign/session_01/capture.pcap data/benign/session_01   # pi_07_conn.png
head -3 data/benign/session_01/conn.log
```

## 4. Attack captures (`pi_08`)

One session per flood type (SYN, UDP, ICMP, HTTP) using the tools in your approved specification, only from Kali inside the isolated testbed. Write down the epoch start/end of each flood (the capture script saves `.start_epoch` and `.end_epoch`; use the exact flood start and end you ran) and the Kali IP. Convert each with `pcap_to_zeek.sh`. Screenshot the capture and conversion of one attack session: `pi_08_attack_capture.png`.

## 5. Manifest and checks (`pi_09`)

Copy `configs/manifest.example.json` to `configs/my_manifest.json`, edit paths, windows and attacker IPs.

```bash
python -m ddosdetect check --manifest configs/my_manifest.json     # pi_09_check.png
```

## 6. Train, evaluate, ablate (`pi_10` to `pi_12`)

```bash
python -m ddosdetect train    --manifest configs/my_manifest.json --model results/run1/bundle_pi.joblib   # pi_10_train.png
bash scripts/run_all.sh configs/my_manifest.json results/run1                                             # pi_11_run_all.png
cat results/run1/results.md                                                                               # pi_12_results.png
```

## 7. Resources and power (`pi_13`, `pi_14`)

In a second terminal run `htop` and screenshot it while the load phase runs (`pi_13_htop.png`). Read the USB power meter at idle and under load (photo `pi_14_power.jpg`), then rerun with the readings:

```bash
python -m ddosdetect benchmark --manifest configs/my_manifest.json --model results/run1/bundle.joblib \
   --out results/run1/pi_benchmark.json --idle 30 --load 60 --power-idle-w <idle W> --power-load-w <load W>
```

## 8. Replay and alerts (`pi_15`)

```bash
python -m ddosdetect monitor --log data/test/syn_01/conn.log --model results/run1/bundle.joblib --alerts results/run1/alerts.jsonl --once
head -2 results/run1/alerts.jsonl                                  # pi_15_alerts.png
```

## Send me

The screenshots, `results/run1/` (copy back with `scp -r pi@<PI_IP>:~/code/results/run1 .`), the manifest, Kali and Pi versions, the tools and rates you used for each flood, and anything that failed. The report will use only what those files show.
