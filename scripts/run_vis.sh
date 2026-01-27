function run()
{
    dataset_dir=$1
    filename=$2
    testlist=$PWD/data/$dataset_dir/$filename.txt
    OUT_DIR=/workplace/exp_lite/png/vis_model/
    MODEL_DIR=/workplace/exp_lite/model/20260106
    GPU_ID=1
    SEGMENT_LENGTH=256
    FREQ_NUM=256
    TEST_TYPE=norandom_length

    python vis_line_result.py \
        testlist="${testlist}" \
        prediction="${OUT_DIR}" \
        gpu_id="${GPU_ID}" \
        segment_length="${SEGMENT_LENGTH}" \
        freq_num="${FREQ_NUM}" \
        test_type="${TEST_TYPE}" \
        +model_path_list="[${MODEL_DIR}/model_FLDNet_256_noaugment.ckpt,${MODEL_DIR}/model_256_dual_254_localloss.ckpt]" \
        +model_type_list="[FLDNet,DualFLDNet]" \
        +th_list="[0.5,0.6,0.7,0.8,0.9]" \
        +sample_count=10 \
        +sample_seed=12345 \
        +sample_vis_dir="${OUT_DIR}" \
        visualize_features=True
}

### top define
dataset_dir="simulate_data_test_frame$frame_num"
dataset_dir1="simulate_data_test_frame512"
dataset_dir4="simulate_data_test_frame256"
dataset_dir2="simulate_data_test_frame128"
dataset_dir3="simulate_data_test_frame64"
# "snr_-10_val" "snr_-12_val" "snr_-14_val" "snr_-16_val" "snr_-18_val" "snr_-26_val" "snr_-20_val" "snr_-22_val" 
filename_list=("snr_-24_val" "snr_-28_val")
list_length=${#filename_list[@]}
index=0
# filename="snr_-26_val"
# run $dataset_dir4 $filename
while [ $index -lt $list_length ]; do
  filename="${filename_list[$index]}"
  echo $filename
  run $dataset_dir4 $filename
  index=$((index + 1))
done
