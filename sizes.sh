case "$name" in
 *p16*) input=16384; output=1; batch=32; ctx=18432; chunk=32768; tokens=81920;;
 *p64*) input=65536; output=1; batch=16; ctx=67584; chunk=65536; tokens=147456;;
 *p128*) input=131072; output=1; batch=8; ctx=133120; chunk=65536; tokens=147456;;
 *p4*) input=4096; output=1; batch=32; ctx=8192; chunk=8192; tokens=32768;;
 *d4*) input=4096; output=1024; batch=128; ctx=8192; chunk=32768; tokens=98304;;
 *) exit 2;;
esac
bs=$((batch / 8))
buckets=1
for ((k=2;k<=bs;k*=2)); do buckets="$buckets $k"; done
echo "case $name input $input output $output batch $batch chunk $chunk context $ctx tokens $tokens"
