# Source this file in bash to use the local ProAct simulation environment.
source /home/kermit/ValeraProject/ProAct/.venv/bin/activate
case $- in *a*) source /home/kermit/ValeraProject/ProAct/.env ;;
  *) set -a; source /home/kermit/ValeraProject/ProAct/.env; set +a ;;
esac
export PATH=/home/kermit/ValeraProject/ProAct/.local_assets/bin:/home/kermit/ValeraProject/ProAct/.local_assets/audio/usr/bin:"$PATH"
export LD_LIBRARY_PATH=/home/kermit/ValeraProject/ProAct/.local_assets/audio/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
