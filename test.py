import time, random
from rmatmul import Matrix
import numpy as np
import neural as neu

"""a = Matrix([[random.random() for _ in range(784)]for _ in range(1)])
b = Matrix([[random.random() for _ in range(128)]for _ in range(784)])

Start = time.time()
for i in range(1000):
    a@b
End = time.time()
print(f" multiplication done in {End - Start:.3f} seconds")


a = [[random.random() for _ in range(784)]for _ in range(1)]
b = [[random.random() for _ in range(128)]for _ in range(784)]


Start = time.time()
for i in range(1000):
    c = np.matmul(a,b)
End = time.time()
print(f" multiplication done in {End - Start:.3f} seconds")"""

a = Matrix([[random.uniform(-0.1,0.1) for _ in range(10)]for _ in range(1)])
print("a", a)
print()

print(neu.relu(a))

neu.save_state('test',neu.w1,neu.w2,6)



