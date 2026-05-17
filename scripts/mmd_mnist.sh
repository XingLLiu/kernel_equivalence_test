for n in 100 200 500 # 1000
do
    echo "Running n=$n"
    python3 experiments/mnist.py --n=$n --m=$n --nrep=100 --gen=True --beta=0.2
done