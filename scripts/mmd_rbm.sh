for n in 500
do
    echo "Running n=$n"
    python3 experiments/rbm.py --n=$n --d=10 --hdim=2 --nrep=100 --gen=True --beta=0.2
done