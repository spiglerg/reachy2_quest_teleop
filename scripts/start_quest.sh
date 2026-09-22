#!/usr/bin/env bash
# Prepare the Meta Quest for a teleop session: check adb, forward the TAVIS app ports, (re)start the app.
#   bash scripts/start_quest.sh              # forward 9500/9501 and restart com.airlab.quest_teleop
#   bash scripts/start_quest.sh --no-launch  # only set up the port forwards
#   QUEST_PACKAGE=com.airlab.quest_teleop bash scripts/start_quest.sh   # other build of the app
set -euo pipefail
PKG="${QUEST_PACKAGE:-com.airlab.quest_teleop}"
VIDEO_PORT="${QUEST_VIDEO_PORT:-9500}"
POSE_PORT="${QUEST_POSE_PORT:-9501}"
LAUNCH=1
[ "${1:-}" = "--no-launch" ] && LAUNCH=0

command -v adb >/dev/null || { echo "adb not found (install android-tools-adb)"; exit 1; }
DEVICES=$(adb devices | awk 'NR>1 && $2=="device" {print $1}')
if [ -z "$DEVICES" ]; then
  echo "no Quest connected/authorized. adb devices says:"; adb devices
  echo "plug the USB cable, put the headset on and accept the USB debugging prompt, then retry"
  exit 1
fi
echo "device: $DEVICES"

adb forward tcp:$VIDEO_PORT tcp:$VIDEO_PORT
adb forward tcp:$POSE_PORT tcp:$POSE_PORT
echo "port forwards:"; adb forward --list | grep -E ":$VIDEO_PORT|:$POSE_PORT"

if ! adb shell pm list packages | grep -q "^package:$PKG$"; then
  echo "app $PKG is not installed on the headset. Install the TAVIS APK once with: adb install -r <quest_teleop.apk>"
  exit 1
fi

if [ $LAUNCH -eq 1 ]; then
  echo "restarting $PKG ..."
  adb shell am force-stop "$PKG"
  adb shell monkey -p "$PKG" -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1 || true
  sleep 2
  if adb shell pidof "$PKG" >/dev/null 2>&1; then
    echo "app running (pid $(adb shell pidof "$PKG"))"
  else
    echo "app did not stay running: put the headset on (it pauses apps when not worn) and rerun, or launch it from the headset menu"
  fi
fi
echo "ready: run e.g.  .venv/bin/python scripts/teleop_reachy2.py --host 10.0.42.100 --dataset-name <name>"
