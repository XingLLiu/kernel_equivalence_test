for n in 1000
do
    echo "Running n=$n"
    python3 experiments/mnist.py --n=$n --m=$n --nrep=100 --gen=True --tol=0.1
done