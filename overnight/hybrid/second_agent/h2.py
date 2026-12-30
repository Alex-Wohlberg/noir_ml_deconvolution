from h1 import *
if __name__=="__main__":
    sig=noise()
    with ProcessPoolExecutor(2) as ex: list(ex.map(frame,[(s,sig) for s in [0]+S]))
