# Train 
## CAVE
``` 
python train_model.py --dataset CAVE
```

## ICVL
```
python train_model.py --dataset ICVL 
```

# Generate
## CAVE
```
python generate.py --idx 5 --simulate --mosaic_save --pan_save --gt_save --data_path ../../code/DATA/ --dataset CAVE --load_demosaic_model /best.pth
```

## ICVL
```
python generate.py --idx 7 --simulate --pan_save --gt_save --data_path ../../code/DATA/ --dataset ICVL --load_demosaic_model /best.pth
```


# test
## Cave
```
# test all
python test1.py --idx 6 --data_path ./CAVE/5/result/mat/

# test assign
python test.py --idx 1 --simulate --data_path ./CAVE/1/result/mat/ --patch_size 16 --data_id paints_ms.mat
```
## ICVL
```
# test all
python test1.py --idx 8 --data_path ./ICVL/7/result/mat/

# test assign
python test.py --idx 1 --simulate --data_path ./ICVL/1/result/mat/ --patch_size 16 --data_id Lehavim_0910-1630.mat
```

# Visualize
## CAVE
python visualize.py --visual_task rgb --spatial_ratio 4 --mat_path ./CAVE/5/result/mat/fused/ --save_path ./CAVE/6/result/rgb/fused/ --data_type fused --data_id jelly_beans_ms.mat --detach --detach_size 25 25 --detach_coordinate 35 429 35 429 --boxcolor b --boxwidth 1

python visualize.py --visual_task rgb --spatial_ratio 4 --mat_path ./CAVE/5/result/mat/gt/ --save_path ./CAVE/6/result/rgb/gt/ --data_type mosaic --data_id jelly_beans_ms.mat --detach --detach_size 25 25 --detach_coordinate 35 429 35 429 --boxcolor b --boxwidth 1

python visualize.py --visual_task diffmap --spatial_ratio 4 --mat_path ./CAVE/5/result/mat/fused/ --mat_path_for_diff ./CAVE/5/result/mat/gt/ --save_path ./CAVE/6/result/rgb/diffmap/ --data_id jelly_beans_ms.mat --detach --detach_size 25 25 --detach_coordinate 35 429 35 429 --boxcolor b --boxwidth 1 --mae_level 32 --sam_level 64




## ICVL
python visualize.py --visual_task rgb --spatial_ratio 4 --mat_path ./ICVL/7/result/mat/fused/ --save_path ./ICVL/8/result/rgb/fused/ --data_type fused --data_id nachal_0823-1132.mat --detach --detach_size 75 75 --detach_coordinate 592 950 592 950 --boxcolor b --boxwidth 3

python visualize.py --visual_task rgb --spatial_ratio 4 --mat_path ./ICVL/7/result/mat/gt/ --save_path ./ICVL/8/result/rgb/gt/ --data_type mosaic --data_id nachal_0823-1132.mat --detach --detach_size 75 75 --detach_coordinate 592 950 592 950 --boxcolor b --boxwidth 3

python visualize.py --visual_task diffmap --spatial_ratio 4 --mat_path ./ICVL/7/result/mat/fused/ --mat_path_for_diff ./ICVL/7/result/mat/gt/ --save_path ./ICVL/8/result/rgb/diffmap/ --data_id nachal_0823-1132.mat --detach --detach_size 75 75 --detach_coordinate 592 950 592 950 --boxcolor b --boxwidth 3 --mae_level 32 --sam_level 64


# simulate
```
# Visualize fused all
python visualize.py --visual_task rgb --spatial_ratio 4 --mat_path ./CAVE/1/result/mat/fused/ --save_path ./CAVE/1/result/rgb/fused/ --data_type fused
python visualize.py --visual_task rgb --spatial_ratio 4 --mat_path ./ICVL/1/result/mat/fused/ --save_path ./ICVL/1/result/rgb/fused/ --data_type fused