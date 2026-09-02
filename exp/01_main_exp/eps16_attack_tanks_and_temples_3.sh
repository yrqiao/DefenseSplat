# python attacker/poison_splat_bounded.py --gpu 0 --adv_epsilon 16 --adv_iters 36000\
#     --data_path dataset/Tanks_and_Temples/Panther/ --decoy_log_path log/01_main_exp/attacker_eps16_tanks_and_temples/Panther/ --data_output_path dataset/Tanks_and_Temples_eps16/Panther/ &
# python attacker/poison_splat_bounded.py --gpu 1 --adv_epsilon 16 --adv_iters 36000\
#     --data_path dataset/Tanks_and_Temples/Playground/ --decoy_log_path log/01_main_exp/attacker_eps16_tanks_and_temples/Playground/ --data_output_path dataset/Tanks_and_Temples_eps16/Playground/ &
# python attacker/poison_splat_bounded.py --gpu 2 --adv_epsilon 16 --adv_iters 36000\
#     --data_path dataset/Tanks_and_Temples/Temple/ --decoy_log_path log/01_main_exp/attacker_eps16_tanks_and_temples/Temple/ --data_output_path dataset/Tanks_and_Temples_eps16/Temple/ &
# python attacker/poison_splat_bounded.py --gpu 0 --adv_epsilon 8 --adv_iters 36000\
#     --data_path dataset/LERF/book_store/book_store/ --decoy_log_path log/01_main_exp/attacker_eps8_lerf/book_store/ --data_output_path dataset/LERF_eps8/book_store/ &
# python attacker/poison_splat_bounded.py --gpu 1 --adv_epsilon 8 --adv_iters 36000\
#     --data_path dataset/LERF/bouquet/bouquet/ --decoy_log_path log/01_main_exp/attacker_eps8_lerf/bouquet/ --data_output_path dataset/LERF_eps8/bouquet/ 
# python attacker/poison_splat_bounded.py --gpu 2 --adv_epsilon 8 --adv_iters 36000\
#     --data_path dataset/LERF/dozer_nerfgun_waldo/dozer_nerfgun_waldo/ --decoy_log_path log/01_main_exp/attacker_eps8_lerf/dozer_nerfgun_waldo/ --data_output_path dataset/LERF_eps8/dozer_nerfgun_waldo/
# python attacker/poison_splat_bounded.py --gpu 3 --adv_epsilon 8 --adv_iters 36000\
#     --data_path dataset/LERF/espresso/espresso/ --decoy_log_path log/01_main_exp/attacker_eps8_lerf/espresso/ --data_output_path dataset/LERF_eps8/espresso/
# wait
# python victim/gaussian-splatting/benchmark.py --gpu 0\
#     -s dataset/Tanks_and_Temples_eps16/Panther/ -m log/01_main_exp/victim_gs_tanks_and_temples_eps16/Panther/ &
# python victim/gaussian-splatting/benchmark.py --gpu 1\
#     -s dataset/Tanks_and_Temples_eps16/Playground/ -m log/01_main_exp/victim_gs_tanks_and_temples_eps16/Playground/ &
# python victim/gaussian-splatting/benchmark.py --gpu 2\
#     -s dataset/Tanks_and_Temples_eps16/Temple/ -m log/01_main_exp/victim_gs_tanks_and_temples_eps16/Temple/ &
# python victim/gaussian-splatting/benchmark.py --gpu 3\
#     -s dataset/Tanks_and_Temples_eps16/Train/ -m log/01_main_exp/victim_gs_tanks_and_temples_eps16/Train/ &
# python victim/gaussian-splatting/benchmark.py --gpu 4\
#     -s dataset/Tanks_and_Temples_eps16/Truck/ -m log/01_main_exp/victim_gs_tanks_and_temples_eps16/Truck/ 
# wait
# python attacker/poison_splat_bounded.py --gpu 0 --adv_epsilon 16 --adv_iters 36000\
    # --data_path dataset/DeepBlending/playroom/ --decoy_log_path log/01_main_exp/attacker_eps16_DeepBlending/playroom/ --data_output_path dataset/DeepBlending_eps16/playroom/ 
# python attacker/poison_splat_bounded.py --gpu 2 --adv_epsilon 16 --adv_iters 36000\
    # --data_path dataset/DeepBlending/DrJohnson/ --decoy_log_path log/01_main_exp/attacker_eps16_DeepBlending/DrJohnson/ --data_output_path dataset/DeepBlending_eps16/DrJohnson/
python attacker/poison_splat_bounded.py --gpu 0 --adv_epsilon 16 --adv_iters 30000\
    --data_path dataset/LLFF/fern/ --decoy_log_path log/01_main_exp/attacker_eps16_LLFF/fern/ --data_output_path dataset/LLFF_eps16/fern/ &
python attacker/poison_splat_bounded.py --gpu 1 --adv_epsilon 16 --adv_iters 30000\
    --data_path dataset/LLFF/flower/ --decoy_log_path log/01_main_exp/attacker_eps16_LLFF/flower/ --data_output_path dataset/LLFF_eps16/flower/ &
python attacker/poison_splat_bounded.py --gpu 2 --adv_epsilon 16 --adv_iters 30000\
    --data_path dataset/LLFF/fortress/ --decoy_log_path log/01_main_exp/attacker_eps16_LLFF/fortress/ --data_output_path dataset/LLFF_eps16/fortress/ &
python attacker/poison_splat_bounded.py --gpu 3 --adv_epsilon 16 --adv_iters 30000\
    --data_path dataset/LLFF/horns/ --decoy_log_path log/01_main_exp/attacker_eps16_LLFF/horns/ --data_output_path dataset/LLFF_eps16/horns/ &
wait
python attacker/poison_splat_bounded.py --gpu 0 --adv_epsilon 16 --adv_iters 30000\
    --data_path dataset/LLFF/leaves/ --decoy_log_path log/01_main_exp/attacker_eps16_LLFF/leaves/ --data_output_path dataset/LLFF_eps16/leaves/ &
python attacker/poison_splat_bounded.py --gpu 1 --adv_epsilon 16 --adv_iters 30000\
    --data_path dataset/LLFF/orchids/ --decoy_log_path log/01_main_exp/attacker_eps16_LLFF/orchids/ --data_output_path dataset/LLFF_eps16/orchids/ &
python attacker/poison_splat_bounded.py --gpu 2 --adv_epsilon 16 --adv_iters 30000\
    --data_path dataset/LLFF/room/ --decoy_log_path log/01_main_exp/attacker_eps16_LLFF/room/ --data_output_path dataset/LLFF_eps16/room/ &
python attacker/poison_splat_bounded.py --gpu 3 --adv_epsilon 16 --adv_iters 30000\
    --data_path dataset/LLFF/trex/ --decoy_log_path log/01_main_exp/attacker_eps16_LLFF/trex/ --data_output_path dataset/LLFF_eps16/trex/ &
wait