import numpy as np

def varycolor(NumberOfPlots):
    # Correct number of input arguments
    if NumberOfPlots < 1:
        return np.array([])
    elif NumberOfPlots == 1:
        return np.array([[0, 1, 0]])
    elif NumberOfPlots == 2:
        return np.array([[0, 1, 0], [0, 1, 1]])
    elif NumberOfPlots == 3:
        return np.array([[0, 1, 0], [0, 1, 1], [0, 0, 1]])
    elif NumberOfPlots == 4:
        return np.array([[0, 1, 0], [0, 1, 1], [0, 0, 1], [1, 0, 1]])
    elif NumberOfPlots == 5:
        return np.array([[0, 1, 0], [0, 1, 1], [0, 0, 1], [1, 0, 1], [1, 0, 0]])
    elif NumberOfPlots == 6:
        return np.array([[0, 1, 0], [0, 1, 1], [0, 0, 1], [1, 0, 1], [1, 0, 0], [0, 0, 0]])
    else:
        EachSec = NumberOfPlots // 5
        ExtraPlots = NumberOfPlots % 5

        ColorSet = np.zeros((NumberOfPlots, 3))

        Adjust = np.zeros(5)
        for m in range(ExtraPlots):
            Adjust[m] = 1

        SecOne = EachSec + Adjust[0]
        SecTwo = EachSec + Adjust[1]
        SecThree = EachSec + Adjust[2]
        SecFour = EachSec + Adjust[3]
        SecFive = EachSec

        for m in range(SecOne):
            ColorSet[m] = [0, 1, m / (SecOne - 1)]

        for m in range(SecTwo):
            ColorSet[m + SecOne] = [0, (SecTwo - m) / SecTwo, 1]

        for m in range(SecThree):
            ColorSet[m + SecOne + SecTwo] = [m / SecThree, 0, 1]

        for m in range(SecFour):
            ColorSet[m + SecOne + SecTwo + SecThree] = [1, 0, (SecFour - m) / SecFour]

        for m in range(SecFive):
            ColorSet[m + SecOne + SecTwo + SecThree + SecFour] = [(SecFive - m) / SecFive, 0, 0]

        return ColorSet
