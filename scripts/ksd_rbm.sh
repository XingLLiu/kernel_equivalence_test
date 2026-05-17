for n in 500
do
    echo "Running n=$n"
    python3 experiments/ksd_rbm.py --n=$n --d=50 --hdim=10 --nrep=100 --gen=True --beta=0.2
done