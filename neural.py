#This will house the neural network
from rmatmul import Matrix
import random, json, data_load as dl

input_mat = w1 = w2 = output_mat = b1 = b2 = None

def initialize():
    global input_mat,w1,w2,output_mat

    input_mat = Matrix([[random.uniform(0,1.0) for _ in range(784)]for _ in range(1)])#put dimensions in reverse
    w1 = Matrix([[random.uniform(-0.1,0.1) for _ in range(128)]for _ in range(784)])
    w2 = Matrix([[random.uniform(-0.1,0.1) for _ in range(10)]for _ in range(128)])
    output_mat = Matrix([[0.0 for _ in range(10)]for _ in range(1)])
    b1 = Matrix([0 for _ in range(128)])
    b2 = Matrix([0 for _ in range(10)])
    
    

def save_state(filename, w1, w2, epoch, b1, b2):
    #Records current w1 w2 and epoch counter
    state = {'epoch':epoch, 'w1':w1.data, 'w2':w2.data, 'b1':b1.data, 'b2': b2.data}
    with open(filename, 'w') as f:
        json.dump(state, f)

def load(filename):
    #Loads w1, w2 and epoch counter
    with open (filename, 'r') as f:
        state = json.load(f)

    return Matrix(state['w1']), Matrix(state['w2']), state['epoch'], Matrix(state['b1']), Matrix(state['b2'])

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

    z2 = z1 @ w2 + b2

    sft = softmax(z2)
    loss = simple_loss(sft, output_mat)
    if sft.data == output_mat.data:
        return "You got the correct answer!" , loss.data
    else:
        return "You got it wrong!", loss.data

def backward():
    pass


def simple_loss(sft,om):
    #It calculates the simple loss
    loss = sft - om
    return loss

if None in (input_mat,w1,w2,output_mat):
    initialize()

def epoch():
    for i in range(60000):
        forward()
#main workflow

external_data = dl.bot_ui(0)
input_mat = external_data[0]
output_mat = external_data[1]

internal_data = load('test')
w1 = internal_data[0]
w2 = internal_data[1]
epoch_no = internal_data[2]
b1 = internal_data[3]
b2 = internal_data[4]

print("Forward pass started.")
print(forward(input_mat,w1,w2,b1,b2,output_mat))
print("Forward pass ended.")




    