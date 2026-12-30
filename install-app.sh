#!/bin/zsh
# Development shortcut: replaces /Applications/ComfyUI-S.app with dist/ComfyUI-S.app (built by make-app.sh).
# If the app is running and its queue is idle, it is quit, replaced and started again; with jobs in the queue nothing
# is touched.
cd "$(dirname "$0")"
SRC=dist/ComfyUI-S.app
DST=/Applications/ComfyUI-S.app
[ -d "$SRC" ] || { echo "Kein Build: $SRC fehlt (erst ./make-app.sh)"; exit 1; }
running=0
if pgrep -f "$DST/Contents/MacOS/ComfyUI-S" >/dev/null; then
  running=1
  port=$(pgrep -fl "$DST/Contents/MacOS/comfyui-s-server" | sed -n 's/.*--port \([0-9]*\).*/\1/p' | head -1)
  busy=$(curl -s -m 2 localhost:${port:-8199}/api/queue | python3 -c 'import json,sys
try: q=json.load(sys.stdin); print(len(q.get("queue_running",[]))+len(q.get("queue_pending",[])))
except Exception: print(-1)')
  if [ "$busy" != "0" ]; then
    echo "App arbeitet gerade oder antwortet nicht, nichts ersetzt."; exit 2
  fi
  osascript -e 'tell application id "com.elef4nt.comfyui-s" to quit' 2>/dev/null
  for i in {1..40}; do pgrep -f "$DST/Contents/MacOS" >/dev/null || break; sleep 0.25; done
  pkill -f "$DST/Contents/MacOS/comfyui-s-server" 2>/dev/null
fi
# wait until the old server has released its port, so the new instance gets the same address (the editor's tabs are
# stored per address)
for i in {1..60}; do pgrep -f "$DST/Contents/MacOS/comfyui-s-server" >/dev/null || break; sleep 0.25; done
rm -rf "$DST.new" "$DST.old"
ditto "$SRC" "$DST.new" || { rm -rf "$DST.new"; echo "Kopieren fehlgeschlagen"; exit 3; }
if [ -e "$DST" ]; then
  mv "$DST" "$DST.old" || { rm -rf "$DST.new"; echo "Sichern fehlgeschlagen"; exit 3; }
fi
if ! mv "$DST.new" "$DST"; then
  [ -e "$DST.old" ] && mv "$DST.old" "$DST"
  rm -rf "$DST.new"
  echo "Ersetzen fehlgeschlagen"
  exit 3
fi
rm -rf "$DST.old"
echo "Ersetzt: $DST ($(/usr/libexec/PlistBuddy -c 'Print CFBundleShortVersionString' "$DST/Contents/Info.plist"))"
[ $running = 1 ] && open "$DST" && echo "Neu gestartet."
exit 0
