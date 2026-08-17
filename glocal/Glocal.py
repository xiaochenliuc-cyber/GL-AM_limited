from SaliencyModel.utils import vis_saliency, grad_abs_norm
# from SaliencyModel.utils import cv2_to_pil, pil_to_cv2, gini
# from accumulation import accumulation
# from difference import difference
# from Zero_to_255 import single_255
#
# from utils_our import getLayers, min_max_scaling, grad_abs_norm_2d, gradient, grad_abs_norm, zoom_4_out, \
#     reduce_channels, \
#     layer_out_grad, attribution_objective_our, attr_grad_our, multi_255_norm, attr_grad_our_for_crop, \
#     attribution_objective_target, attr_grad_target, attr_grad_iteration, attribution_objective_iteration, \
#     grad_abs_norm_1
#
from utils_common import setting
# from san_iteration import san_iteration,
from CARN_local_submain import CARN_local
from SAN_local_submain import SAN_local
from General_local_submain import General_local
from SAN_global_submain import SAN_global,CARN_global,General_global

'''==============='''


def local_explaination(args):
    '''Settings'''

    model_name = args.model_name

    if model_name == "SAN@Base":
        SAN_local(args)

    elif model_name == "CARN@Base":

        CARN_local(args)
    elif model_name == "RCAN@Base" or model_name == "RRDBNet@Base" or model_name == "RNAN@Base":

        General_local(args)

def global_explaination(args):
    model_name = args.model_name
    if model_name == "SAN@Base":
        SAN_global(args)
    elif model_name == "CARN@Base":
        CARN_global(args)
    elif model_name == "RCAN@Base" or model_name == "RRDBNet@Base" or model_name == "RNAN@Base":
        General_global(args)





