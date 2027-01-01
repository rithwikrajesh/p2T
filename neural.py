#This will house the neural network
from rmatmul import Matrix
import random, json, data_load as dl, time

chars = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
input_mat = w1 = w2 = output_mat = b1 = b2 = None

def initialize():
    global w1,w2,b1,b2

    #put dimensions in reverse, 1x784 @ 784x256 -> 1x256 @ 256x62 -> 1x62
    w1 = Matrix([[random.uniform(-0.1,0.1) for _ in range(256)]for _ in range(784)])
    w2 = Matrix([[random.uniform(-0.1,0.1) for _ in range(62)]for _ in range(256)])
    b1 = Matrix([[0 for _ in range(256)]])
    b2 = Matrix([[0 for _ in range(62)]])
    
    

def save_state(filename, w1, w2, b1, b2,index):
    #Records current w1 w2 and epoch counter
    state = {'w1':w1.data, 'w2':w2.data, 'b1':b1.data, 'b2': b2.data, 'index':index}
    with open(filename, 'w') as f:
        json.dump(state, f)

def load(filename):
    #Loads w1, w2 and epoch counter
    with open (filename, 'r') as f:
        state = json.load(f)

    return Matrix(state['w1']), Matrix(state['w2']), Matrix(state['b1']), Matrix(state['b2']), state['index']

def softmax(m):
    '''Upgrade to accomodate for a n*m matrix'''
    #Performs softmax on a given 1xn matrix
    sum = 0
    for i in range(len(m.data[0])):
        m.data[0][i] = Matrix.E ** m.data[0][i]
        sum+=m.data[0][i]

    for i in range(len(m.data[0])):
        m.data[0][i] = m.data[0][i]/sum #for human output multiply with 100

    return m

def relu(m):
    #Rectified linear unit
    new = Matrix.jargon(m.rows,m.cols)
    for i in range(len(m.data)):
        for j in range(len(m.data[i])):
            if m.data[i][j]<0:
                new.data[i][j] = 0
            else:
                new.data[i][j] = m.data[i][j]
    return new

def forward(i,w1,w2,b1,b2,output_mat):
    #performs some calculations
    z1 = i @ w1 + b1
    a1 = relu(z1)

    z2 = a1 @ w2 + b2

    sft = softmax(z2)
    loss = simple_loss(sft, output_mat)
    return sft, a1, z1,loss

def backward(i,w1,w2,b1,b2,z1,a1,dZ2,lr = 0.01):
    dW2 = a1.transpose() @ dZ2
    dB2 = dZ2

    dA1 = dZ2 @ w2.transpose()
    dZ1 = Matrix([[dA1.data[0][j] if z1.data[0][j] > 0 else 0 for j in range(256)]])

    dW1 = i.transpose() @ dZ1
    dB1 = dZ1

    w1 = w1 - dW1 * lr
    b1 = b1 - dB1 * lr
    w2 = w2 - dW2 * lr
    b2 = b2 - dB2 * lr

    return w1,w2,b1,b2
    
def simple_loss(sft,om):
    #It calculates the simple loss
    loss = sft - om
    return loss

def epoch():
    for i in range(60000):
        forward()

def train(w1,w2,b1,b2,count,filename):
    internal_data = load(filename)
    #return Matrix(state['w1']), Matrix(state['w2']), Matrix(state['b1']), Matrix(state['b2']), state['index']
    w1 = internal_data[0]
    w2 = internal_data[1]
    b1 = internal_data[2]
    b2 = internal_data[3]
    index = internal_data[4]

    #used to calculate eta
    start = time.time()
    for i in range(index, index + count):
        img_idx = i % 697932
        external_data = dl.e_bot_ui(img_idx)
        input_mat = external_data[0]
        output_mat = external_data[1]
        f_res = forward(input_mat,w1,w2,b1,b2,output_mat)
        #return sft, a1, z1, loss
        #backward(i,w1,w2,b1,b2,z1,a1,dZ2,lr = 0.01):
        b_res = backward(input_mat,w1,w2,b1,b2,f_res[2],f_res[1],f_res[3])
        #return w1,w2,b1,b2
        w1 = b_res[0]
        w2 = b_res[1]
        b1 = b_res[2]
        b2 = b_res[3]
        #keeps track of epochs and eta
        if (i+1)%100 == 0:
            done = i - index + 1
            elapsed = time.time() - start
            tot_time = (elapsed/done) * count
            time_left = tot_time - elapsed
            hr,min,sec = time_left//3600,(time_left%3600)//60, time_left%60
            print(f"Epoch {done} | Time left: {hr:.0f}hr {min:.0f}m {sec:.0f}s")#,end = '\r', flush=True)

        #saves the data after every 5000 images
        if(i+1)%5000 == 0:
            save_state(filename,w1,w2,b1,b2,(i+1) % 697932) 

    #saves the data after every train cycle is finished
    else:
        save_state(filename,w1,w2,b1,b2,(i+1) % 697932)
        return w1, w2, b1, b2

def test(photo_no,filename):
    w1,w2,b1,b2,index = load(filename)

    external_data = dl.e_bot_ui(photo_no)
    input_mat = external_data[0]
    output_mat = external_data[1]

    f_res = forward(input_mat,w1,w2,b1,b2,output_mat)
    #return sft, a1, z1, loss

    ans = max(f_res[0].data[0])
    for i in range(62):
        if f_res[0].data[0][i] == ans:
            print("Expected answer:",chars[output_mat.data[0].index(1)], end = ' ')
            print("Answer we got:",chars[i],end = ' ')
            print(f"Confidence: {ans*100:.2f}%")
            if output_mat.data[0].index(1) == i:
                correct_count = 1
            else:
                correct_count = 0
                

    '''print("Conf_list: ",end = ' ')
    for i in f_res[0].data[0]:
        print(f"{i*100:.2f}%",end = ' ')'''
    return correct_count
    
if None in (w1,w2,b1,b2):
    initialize()


def train_cycle(count):
    #describe how many images you want to train
    Start = time.time()
    print("Training started.")
    train(w1,w2,b1,b2,count,'emnist')
    End = time.time()
    print(f"Training ended in {End - Start:.3f} seconds")


def test_cycles(imgs,start,prt = False):
    #describe how many images you want to test
    count = 0
    for i in range(imgs):
        cc = test(start+i,'emnist')
        count += cc
        if prt == True:
            dl.e_human_ui(start+i)
    print(count,'/'+ str(imgs) ,'correct.')

#train_cycle(100000)
test_cycles(1000,600000)  










      




    