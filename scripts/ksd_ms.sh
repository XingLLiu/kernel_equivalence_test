# fixed theta
for n in 200 500 1000 2000
do
    echo "Running n=$n"
    python3 experiments/ksd_gauss.py --n=$n --d=1 --nrep=100 --gen=True --theta=0.250587 --dir="ksd_ms_sample_size"
done

# varying theta
for n in 200
do
    for theta in 0.084457 0.164857 0.250587 0.500311
    do
        echo "Running n=$n"
        python3 experiments/ksd_gauss.py --n=$n --d=1 --nrep=100 --gen=True --theta=$theta --dir="ksd_ms_theta"
    done
done

# power selected theta
for n in 200 500 1000 2000 #5000
do
    for d in 1 # 1 10 50 100
    do
        echo "Running n=$n d=$d"
        python3 experiments/ksd_gauss.py --n=$n --d=$d --nrep=100 --gen=True --beta=0.2 --dir="ksd_power_theta"
    done
done
