export CUDA_VISIBLE_DEVICES=0

model_name=DeformableTST_PAMA

python -u run.py \
  --is_training 1 \
  --model "$model_name" \
  --model_id Traffic \
  --root_path "../dataset/traffic/" \
  --data_path traffic.csv \
  --data custom \
  --n_vars 862 \
  --seq_len 96 \
  --stem_ratio 1 \
  --pred_len 96 \
  --local_window 4 \
  --dilation_levels 0 \
  --pama_period 12 \
  --period_count 2 \
  --depths 1 1 1 1 \
  --stage_spec D D D D \
  --dims 32 64 128 256 \
  --expansion 4 \
  --batch_size 32 \
  --learning_rate 0.001 \
  --train_epochs 50 \
  --warmup_epochs 5 \
  --optimizer AdamW \
  --weight_decay 0.05 \
  --lradj cos \
  --itr 1

python -u run.py \
  --is_training 1 \
  --model "$model_name" \
  --model_id Traffic \
  --root_path "../dataset/traffic/" \
  --data_path traffic.csv \
  --data custom \
  --n_vars 862 \
  --seq_len 96 \
  --stem_ratio 1 \
  --pred_len 192 \
  --local_window 0 \
  --dilation_levels 1 \
  --pama_period 24 \
  --period_count 3 \
  --depths 1 1 1 1 \
  --stage_spec D D D D \
  --dims 32 64 128 256 \
  --expansion 4 \
  --batch_size 32 \
  --learning_rate 0.001 \
  --train_epochs 50 \
  --warmup_epochs 5 \
  --optimizer AdamW \
  --weight_decay 0.05 \
  --lradj cos \
  --itr 1


python -u run.py \
  --is_training 1 \
  --model "$model_name" \
  --model_id Traffic \
  --root_path "../dataset/traffic/" \
  --data_path traffic.csv \
  --data custom \
  --n_vars 862 \
  --seq_len 96 \
  --stem_ratio 1 \
  --pred_len 336 \
  --local_window 0 \
  --dilation_levels 0 \
  --pama_period 3 \
  --period_count 2 \
  --depths 1 1 1 1 \
  --stage_spec D D D D \
  --dims 32 64 128 256 \
  --expansion 4 \
  --batch_size 32 \
  --learning_rate 0.001 \
  --train_epochs 50 \
  --warmup_epochs 5 \
  --optimizer AdamW \
  --weight_decay 0.05 \
  --lradj cos \
  --itr 1


python -u run.py \
  --is_training 1 \
  --model "$model_name" \
  --model_id Traffic \
  --root_path "../dataset/traffic/" \
  --data_path traffic.csv \
  --data custom \
  --n_vars 862 \
  --seq_len 96 \
  --stem_ratio 1 \
  --pred_len 720 \
  --local_window 4 \
  --dilation_levels 0 \
  --pama_period 2 \
  --period_count 2 \
  --depths 1 1 1 1 \
  --stage_spec D D D D \
  --dims 32 64 128 256 \
  --expansion 4 \
  --batch_size 32 \
  --learning_rate 0.001 \
  --train_epochs 50 \
  --warmup_epochs 5 \
  --optimizer AdamW \
  --weight_decay 0.05 \
  --lradj cos \
  --itr 1
