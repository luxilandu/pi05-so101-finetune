@echo off
REM Remote rollout client for Windows (SO-101 follower + two OpenCV cameras).
REM
REM 1) Keep an SSH local port forward open in another window, e.g.:
REM      ssh -N -L 17447:127.0.0.1:7447 root@<gpu-host> -p <ssh-port>
REM 2) Edit the endpoint below to match the LOCAL port (17447 in the example).
REM 3) Edit COM port and camera indices for your machine.
REM    Camera keys MUST be front and wrist.
REM
REM For guided RTC: replace --inference.mode=chunk with --inference.mode=rtc_guided
REM and remove the --inference.chunk_merge=aligned line.

lerobot-rollout ^
  --inference.type=remote ^
  --inference.endpoint=tcp/127.0.0.1:17447 ^
  --inference.deployment=put_tissue ^
  --inference.mode=chunk ^
  --inference.chunk_merge=aligned ^
  --inference.encoding=jpeg ^
  --inference.jpeg_quality=85 ^
  --inference.semantics=so101-degrees-gripper-percent-v1 ^
  --robot.type=so101_follower ^
  --robot.port=COM4 ^
  --robot.id=my_so101_follower ^
  --robot.use_degrees=true ^
  --robot.cameras="{ wrist: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30}, front: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}}" ^
  --fps=30 ^
  --task="put the tissue into the bowl" ^
  --interactive=true
