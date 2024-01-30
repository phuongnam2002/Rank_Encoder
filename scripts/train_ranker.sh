timestamp=`date "+%Y%0m%0d_%T"`
model_dir="model_ranker"
data_dir="/home/black/rank_encoder/data"
wandb_run_name="namdp_ranker_T1_2024"
s="123"
lr="5e-5"

CUDA_VISIBLE_DEVICES=2 python train.py \
        --model_dir $model_dir \
        --data_dir $data_dir\
        --token_level word-level \
        --dense_model_type unsim-cse-vietnamese-dense \
        --ranker_model_type supsim-cse-vietnamese-ranker \
        --logging_steps 50 \
        --save_steps 50 \
        --wandb_run_name $wandb_run_name \
        --gpu_id 2 \
        --seed $s \
        --num_train_epochs 10 \
        --train_batch_size 1024 \
        --eval_batch_size 32 \
        --max_seq_len_query 64 \
        --max_seq_len_document 256 \
        --learning_rate $lr \
        --early_stopping 25 \
        --pooler_type avg \
        --gradient_checkpointing \
        --tuning_metric recall_bm_history_v400_1 \
        --loss_type hinge \
        --sim_fn dot \
        --pretrained_dense_path /home/black/colbert/model \
        --pretrained \
        --pretrained_ranker_path /home/black/colbert/model