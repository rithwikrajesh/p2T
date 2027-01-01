#loads in data from the MNIST dataset
from rmatmul import Matrix

chars = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'

def m_human_ui(index):
    #function that prints any entry in the MNIST set in a way humans can understand
    with open ("data/MNIST/raw/train-images-idx3-ubyte",'rb') as f:
        f.seek(16 + index * 784)
        dat = list(f.read(784))

    lis = [[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[]]
    for i in range(28):
        for j in range(28):
            lis[i].append(dat[i*28+j])
    lis = Matrix(lis)
    print(lis)


    with open ("data/MNIST/raw/train-labels-idx1-ubyte",'rb') as f:
        f.seek(8 + index)
        ans = list(f.read(1))
    
    ans = Matrix([ans])
    #one-hot encoding
    print("Answer:" ,ans)

def m_bot_ui(index):
    #a function meant for backend analysis
    with open ("data/MNIST/raw/train-images-idx3-ubyte",'rb') as f:
        f.seek(16 + index * 784)
        dat = list(f.read(784))
    
    dat = Matrix([dat])
    #normalize
    dat = dat * (1/255)

    with open ("data/MNIST/raw/train-labels-idx1-ubyte",'rb') as f:
        f.seek(8 + index)
        digit = list(f.read(1))

    #one-hot encoding
    ans = Matrix([[1 if i == digit[0] else 0 for i in range(10)]])

    return dat, ans


def e_human_ui(index):
    #function that prints any entry in the MNIST set in a way humans can understand
    with open ("data/EMNIST/raw/emnist-byclass-train-images-idx3-ubyte",'rb') as f:
        f.seek(16 + index * 784)
        dat = list(f.read(784))


    lis = [[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[]]
    for i in range(28):
        for j in range(28):
            lis[i].append(dat[i*28+j])
    lis = Matrix(lis).transpose()
    print(lis)


    with open ("data/EMNIST/raw/emnist-byclass-train-labels-idx1-ubyte",'rb') as f:
        f.seek(8 + index)
        ans = list(f.read(1))
    
    print("Answer:" ,chars[ans[0]])

def e_bot_ui(index):
    #a function meant for backend analysis
    with open ("data/EMNIST/raw/emnist-byclass-train-images-idx3-ubyte",'rb') as f:
        f.seek(16 + index * 784)
        dat = list(f.read(784))
    
    dat = Matrix([dat])
    #normalize
    dat = dat * (1/255)

    with open ("data/EMNIST/raw/emnist-byclass-train-labels-idx1-ubyte",'rb') as f:
        f.seek(8 + index)
        digit = list(f.read(1))

    #one-hot encoding
    ans = Matrix([[1 if i == digit[0] else 0 for i in range(62)]])

    return dat, ans




