from Glocal import local_explaination,global_explaination
import numpy as np
import argparse
import os
import torch


def add_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path",
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_images", "3.png"),
                        help="choose a data set to use")

    '''In this demo, the avaiable SR networks include:
        'RCAN  bingo',
        'CARN'    no and now is fine, on 20th Nov,
        'RRDBNet' bingo,
        'RNAN'  bingo, 
        'SAN'    no and now is fine, on 20th Nov
        '''
    '''np.save to args.save_path'''
    parser.add_argument("--model_name", default="CARN@Base")
    parser.add_argument("--save_path", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"))
    parser.add_argument("--IOR", default="global")  #local or global
    parser.add_argument("--start_w", default=20,type=int)
    parser.add_argument("--start_h", default=20,type=int)
    parser.add_argument("--window_size", default=16,type = int)
    parser.add_argument("--upsampling_factor", default=4,type = int)

    return parser.parse_args()


def main(args):
    # load data
    if args.IOR == "local":
        local_explaination(args)
    else:
        global_explaination(args)

if __name__ == '__main__':
    args = add_arguments()
    print(args)
    main(args)