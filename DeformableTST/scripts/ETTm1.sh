export CUDA_VISIBLE_DEVICES=0

model_name=DeformableTST_PAMA

python -u run.py \
  --is_training 1 \
  --model "$model_name" \
  --model_id ETTm1 \
  --root_path "../dataset/ETT-small/" \
  --data_path ETTm1.csv \
  --data ETTm1 \
  --n_vars 7 \
  --seq_len 96 \
  --stem_ratio 1 \
  --pred_len 96 \
  --local_window 4 \
  --dilation_levels 4 \
  --pama_period 16 \
  --period_count 4 \
  --depths 1 1 1 1 \
  --stage_spec D D D D \
  --dims 32 64 128 256 \
  --expansion 1 \
  --batch_size 512 \
  --learning_rate 0.0005 \
  --train_epochs 50 \
  --warmup_epochs 5 \
  --optimizer AdamW \
  --weight_decay 0.05 \
  --lradj cos \
  --itr 1


python -u run.py \
  --is_training 1 \
  --model "$model_name" \
  --model_id ETTm1 \
  --root_path "../dataset/ETT-small/" \
  --data_path ETTm1.csv \
  --data ETTm1 \
  --n_vars 7 \
  --seq_len 96 \
  --stem_ratio 1 \
  --pred_len 192 \
  --local_window 32 \
  --dilation_levels 2 \
  --pama_period 16 \
  --period_count 4 \
  --depths 1 1 1 1 \
  --stage_spec D D D D \
  --dims 16 32 64 128 \
  --expansion 4 \
  --batch_size 512 \
  --learning_rate 0.0005 \
  --train_epochs 50 \
  --warmup_epochs 5 \
  --optimizer AdamW \
  --weight_decay 0.05 \
  --lradj cos \
  --itr 1


python -u run.py \
  --is_training 1 \
  --model "$model_name" \
  --model_id ETTm1 \
  --root_path "../dataset/ETT-small/" \
  --data_path ETTm1.csv \
  --data ETTm1 \
  --n_vars 7 \
  --seq_len 96 \
  --stem_ratio 1 \
  --pred_len 336 \
  --local_window 4 \
  --dilation_levels 4 \
  --pama_period 16 \
  --period_count 4 \
  --depths 1 1 1 1 \
  --stage_spec D D D D \
  --dims 16 32 64 128 \
  --expansion 2 \
  --batch_size 512 \
  --learning_rate 0.0005 \
  --train_epochs 50 \
  --warmup_epochs 5 \
  --optimizer AdamW \
  --weight_decay 0.05 \
  --lradj cos \
  --itr 1


python -u run.py \
  --is_training 1 \
  --model "$model_name" \
  --model_id ETTm1 \
  --root_path "../dataset/ETT-small/" \
  --data_path ETTm1.csv \
  --data ETTm1 \
  --n_vars 7 \
  --seq_len 96 \
  --stem_ratio 1 \
  --pred_len 720 \
  --local_window 12 \
  --dilation_levels 6 \
  --pama_period 32 \
  --period_count 2 \
  --depths 1 1 1 1 \
  --stage_spec D D D D \
  --dims 32 64 128 256 \
  --expansion 2 \
  --batch_size 512 \
  --learning_rate 0.0005 \
  --train_epochs 50 \
  --warmup_epochs 5 \
  --optimizer AdamW \
  --weight_decay 0.05 \
  --lradj cos \
  --itr 1
