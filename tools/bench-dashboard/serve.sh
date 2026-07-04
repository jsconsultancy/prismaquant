#!/bin/bash
cd /home/jason/bench-dashboard
pkill -f "http.server 8888" 2>/dev/null; sleep 1
exec python3 -m http.server 8888 --bind 0.0.0.0
