#This will house the neural network
from rmatmul import Matrix
import random, json, data_load as dl

input_mat = w1 = w2 = output_mat = b1 = b2 = None

def initialize():
    global w1,w2,b1,b2

    #put dimensions in reverse
    w1 = Matrix([[random.uniform(-0.1,0.1) for _ in range(128)]for _ in range(784)])
    w2 = Matrix([[random.uniform(-0.1,0.1) for _ in range(10)]for _ in range(128)])
    b1 = Matrix([[0 for _ in range(128)]])
    b2 = Matrix([[0 for _ in range(10)]])
    
    

def save_state(filename, w1, w2, b1, b2):
    #Records current w1 w2 and epoch counter
    state = {'w1':w1.data, 'w2':w2.data, 'b1':b1.data, 'b2': b2.data}
    with open(filename, 'w') as f:
        json.dump(state, f)

def load(filename):
    #Loads w1, w2 and epoch counter
    with open (filename, 'r') as f:
        state = json.load(f)

    return Matrix(state['w1']), Matrix(state['w2']), Matrix(state['b1']), Matrix(state['b2'])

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
    for i in range(len(m.data)):
        for j in range(len(m.data[i])):
            if m.data[i][j]<0:
                m.data[i][j] = 0
    return m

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
    dZ1 = Matrix([[dA1.data[0][j] if z1.data[0][j] > 0 else 0 for j in range(128)]])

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

if None in (w1,w2,b1,b2):
    initialize()

def epoch():
    for i in range(60000):
        forward()
#main workflow
#save_state('test', w1, w2, b1, b2)
'''external_data = dl.bot_ui(0)
input_mat = external_data[0]
output_mat = external_data[1]'''


def train(w1,w2,b1,b2,count):
    internal_data = load('test')
    #return Matrix(state['w1']), Matrix(state['w2']), Matrix(state['b1']), Matrix(state['b2'])
    w1 = internal_data[0]
    w2 = internal_data[1]
    b1 = internal_data[2]
    b2 = internal_data[3]

    for i in range(count):
        external_data = dl.bot_ui(i)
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

        if (i+1)%100 == 0:
            print("Epoch",i+1)

    else:
        save_state('test',w1,w2,b1,b2)
        return w1, w2, b1, b2

def test(photo_no):
    w1,w2,b1,b2 = load('test')

    external_data = dl.bot_ui(photo_no)
    input_mat = external_data[0]
    output_mat = external_data[1]

    f_res = forward(input_mat,w1,w2,b1,b2,output_mat)
    #return sft, a1, z1, loss

    ans = max(f_res[0].data[0])
    for i in range(10):
        if f_res[0].data[0][i] == ans:
            print("Expected answer:",output_mat.data[0].index(1), end = ' ')
            print("Answer we got:",i,end = ' ')
            print(f"Confidence: {ans*100:.2f}%")

    '''print("Conf_list: ",end = ' ')
    for i in f_res[0].data[0]:
        print(f"{i*100:.2f}%",end = ' ')'''
    


'''print("Training started.")
train(w1,w2,b1,b2,10000)
print("Training ended.")


'''

for i in range(5):
    dl.human_ui(i+58900)
    test(i+58900)
      




    