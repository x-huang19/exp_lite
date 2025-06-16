# filename_list=("snr_-10_val" "snr_-12_val" "snr_-14_val" "snr_-16_val" "snr_-18_val" "snr_-20_val")
filename_list=("snr_-12_val" "snr_-14_val" "snr_-16_val" "snr_-18_val" "snr_-20_val" "snr_-22_val" "snr_-24_val" "snr_-26_val")
list_length=${#filename_list[@]}
index=0
while [ $index -lt $list_length ]; do
  filename="${filename_list[$index]}"
  echo $filename
  testlist=/workplace/exp_lite/data/simulate_data_train_only_intermittency/$filename.txt
  python hmm_test.py --dataset $testlist --output_dir /workplace/exp_lite/result/hmm_result --output_name $filename
  index=$((index + 1))
done