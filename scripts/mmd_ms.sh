for n in 200 500 1000 5000
do
    for d in 1 10 50 100
    do
        for theta in 0.173627 0.213962 0.417074 0.213962 0.173627 0.213962 0.417074
        do
            echo "Running n=$n d=$d"
            python3 experiments/gauss.py --n=$n --d=$d --nrep=100 --gen=True --theta=$theta #&
        done
    done
    wait
done