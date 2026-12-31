#Just wainted to make matrix library for myself
error = {'add':'matrix addition error, dimensions do not match'}

class Matrix:
    #constants
    E = 2.718281828459045

    def __init__(self,data):
        self.data = data
        self.rows = len(data)
        self.cols = len(data[0])
    
    def __str__(self):
        #print a matrix
        string = ''
        mx_no = list()
        for i in range(self.cols):
            #accounts for decimals
            mx = max((len(f"{row[i]:.3f}" if isinstance(row[i], float) else str(row[i])) for row in self.data))
            mx_no.append(mx)

        for i in range(len(self.data)):
            for j in range(len(self.data[i])):
                sub_str = self.data[i][j]
                if isinstance(sub_str, float):
                    sub_str = f"{sub_str:.3f}"
                string += str(sub_str) + ' ' *(mx_no[j]+1 - len(str(sub_str)))
            string+='\n'
        return string.strip()

    @classmethod
    def jargon(cls,rows,cols):
        #create a jargon matrix
        m = rows 
        n = cols
        mat = []
        for i in range(m):
            row = []
            for i in range(n):
                row.append(0)
            mat.append(row)
        return cls(mat)
                    
    def transpose(self):
        #transpose function
        x = 0
        new = Matrix.jargon(self.cols, self.rows)
        for i in self.data:
            y = 0
            for j in i:
                new.data[y][x] = j
                y+=1
            x+=1
        return new

    def __add__(self,other):
        #Add two matrices
        res = Matrix.jargon(self.rows,self.cols)
        for i in range(self.rows):
            for j in range(other.cols):
                res.data[i][j] = self.data[i][j] + other.data[i][j]
        return res
    
    @staticmethod
    def lin_mult(x,y):
        #calculates the linear mult product
        sum = 0
        for i in range(len(x)):
            sum+=x[i]*y[i]
        return sum
    
    def __matmul__(self,other):
        #Multiply two matrices
        res = Matrix.jargon(self.rows,other.cols)
        other = other.transpose()

        for i in range(len(self.data)):
            for j in range(len(other.data)):
                res.data[i][j] = self.lin_mult(self.data[i],other.data[j])
        return res 
    def __sub__(self,other):
            #Subtract two matrices
            res = Matrix.jargon(self.rows,self.cols)
            for i in range(self.rows):
                for j in range(other.cols):
                    res.data[i][j] = self.data[i][j] - other.data[i][j]
            return res

    def __mul__(self,other):
        #Scalar multiplication
        res = Matrix.jargon(self.rows,self.cols)
        for i in range(len(self.data)):
            for j in range(len(self.data[0])):
                res.data[i][j]+= self.data[i][j] * other
        return res

    @staticmethod
    def scalar_add(self,other):
        #Adding a single number to all elements of a matrix
        res = Matrix.jargon(self.rows,self.cols)
        for i in range(len(res.data)):
            for j in range(len(res.data[0])):
                res.data[i][j]= self.data[i][j]+ other
        return res

    @staticmethod
    def scalar_sub(self,other):
         #Subbing a single number to all elements of a matrix
        res = Matrix.jargon(self.rows,self.cols)
        for i in range(len(res.data)):
            for j in range(len(res.data[0])):
                res.data[i][j]= self.data[i][j]- other
        return res

    





    




