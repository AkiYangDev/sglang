set -eu
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64:/usr/local/lib:$LD_LIBRARY_PATH
python3 -u /work/hold.py >"/out/$TAG.hold" 2>&1 &
holder=$!
until test -f "/out/$TAG.held";do kill -0 "$holder";sleep 1;done
bash /work/serve84.sh &
server=$!
wait -n "$server" "$holder"
