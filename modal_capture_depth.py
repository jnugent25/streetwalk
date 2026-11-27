"""Re-run the four-panorama v3 scene, saving normalized depth and telemetry."""
import modal
from modal_splatanything import image, volume, ROOT

app = modal.App('streetwalk-capture-depth')
capture_image = (image.add_local_file('modal_splatanything.py', '/root/modal_splatanything.py')
                 .add_local_file('capture_normalized_depth.py', '/opt/streetwalk/capture_normalized_depth.py')
                 .add_local_file('run_pano24_v3.py', '/opt/streetwalk/run_pano24_v3.py'))


@app.function(image=capture_image, gpu='A100-80GB', volumes={'/vol': volume}, timeout=3600)
def run():
    import csv
    import os
    import subprocess
    import threading
    import uuid
    from datetime import datetime, timezone
    from pathlib import Path

    root = Path('/vol/splatanything-v3')
    name = 'pano36-four-sam'
    out = root / 'runs' / ('depth-' + uuid.uuid4().hex[:12])
    out.mkdir(parents=True)
    print(f'Run directory: {out}', flush=True)
    stop = threading.Event()

    def monitor():
        with (out / 'gpu_metrics.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['timestamp_utc', 'gpu_util_pct', 'memory_controller_util_pct', 'memory_used_mib', 'memory_total_mib', 'power_w'])
            while not stop.is_set():
                try:
                    result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw', '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True, timeout=5)
                    writer.writerow([datetime.now(timezone.utc).isoformat(), *next(csv.reader(result.stdout.splitlines(), skipinitialspace=True))])
                    f.flush()
                except (OSError, subprocess.SubprocessError, StopIteration) as exc:
                    print(f'Telemetry error: {exc}', flush=True)
                    break
                stop.wait(1)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    cmd = ['python', '-u', '/opt/streetwalk/capture_normalized_depth.py', '--scene', str(root/'inputs'/name), '--cache', str(root/'preprocessed'/(name+'-756-v2')), '--out', str(out), '--weights', str(root/'weights')]
    try:
        with (out / 'log.txt').open('w') as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env={**os.environ, 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'})
            for line in proc.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            if proc.wait():
                raise RuntimeError(f'Depth capture failed; see {out}/log.txt')
    finally:
        stop.set()
        thread.join(timeout=10)
        volume.commit()
    print(f'Depth capture complete: {out}', flush=True)
