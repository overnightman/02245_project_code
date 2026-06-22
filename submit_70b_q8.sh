#!/bin/sh
#BSUB -J fwi_70b_q8
#BSUB -q gpua100
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=16GB]"
#BSUB -R "select[gpu80gb]"
#BSUB -W 4:00
#BSUB -o fwi_70b_q8_%J.out
#BSUB -e fwi_70b_q8_%J.err

export OLLAMA_MODELS=/work3/$USER/ollama_models
export PATH=$HOME/.local/bin:$PATH
export LD_LIBRARY_PATH=$HOME/.local/lib/ollama:$LD_LIBRARY_PATH

ollama serve > ollama_server_%J.log 2>&1 &
OLLAMA_PID=$!
sleep 10

source ~/projects/.venv/bin/activate
cd ~/projects/02445_Stat/02245_project_code
python elicit_fwi_ollama.py --model llama3.1:70b-instruct-q8_0 --input data/results.json

kill $OLLAMA_PID
