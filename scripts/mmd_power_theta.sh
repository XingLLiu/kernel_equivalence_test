for d in 1 2 4 6 8 10
do
    for n in 200 500 1000 5000
    do
        echo "Running d=$d, n=$n"
        python3 experiments/gauss.py --n=$n --d=$d --nrep=100 --gen=True --beta=0.2 --dir="power_theta"
    done
done
