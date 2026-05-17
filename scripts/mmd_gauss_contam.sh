for n in 200 500 1000 2000
do
    for d in 1
    do
        echo "Running n=$n d=$d"
        python3 experiments/gauss_contam.py --n=$n --d=$d --nrep=100 --gen=True --tol=0.1
    done
    wait
done