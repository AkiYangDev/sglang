set -eu
cd /work
exec >/out/$TAG.test 2>&1
until grep -q 'ready to roll' /out/$TAG.log; do sleep 4; done
python3 -I -u -c 'import sys;sys.path.insert(0,"/work");from match import make,send;result=send(make("three",2002,4));print("warmup",result["prompt"],result["output"])'
python3 -I -u match.py profile "$TAG" three
echo PROFILE_OK
