#!/bin/bash
# full pipeline for one scenario into its own folders
S=$1; D=/home/claude/cnl/data_$S; O=/home/claude/cnl/out_$S
mkdir -p $D $O
python3 generate.py $S $D > $O/log.txt 2>&1 && python3 unify.py $D >> $O/log.txt 2>&1 && cp $D/entity_resolution.json $O/ && \
python3 engine.py $D $O >> $O/log.txt 2>&1 && python3 upsell.py $D $O >> $O/log.txt 2>&1 && python3 opportunities.py $D $O >> $O/log.txt 2>&1 && echo "$S done" >> $O/log.txt
