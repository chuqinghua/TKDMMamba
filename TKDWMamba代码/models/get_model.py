
from .speformer import speformer
from .ssftt import ssftt
from .sprn import SPRN
from .mscadc import MSCADC
from .HKNAS_3D import HKNAS_3D
from .MiM import MiM
from .slimamba import SliMamba
from .mamba3d import mamba3d
from .DSFormer import DSFormer
from .hybridsn import hybridsn
from .MambaHSI_Plus import MambaHSIPlus
from .mambaHSI import mambahsi
from .mambaLG import mambalg
from .HSIMFormer import HSIMFormer
from .TKWMuamba import tkdwmaba

def get_model(model_name, dataset_name, patch_size):
    # example: model_name='cnn3d', dataset_name='pu'
    if model_name == 'm3ddcnn':
        model = m3ddcnn(dataset_name, patch_size)

    elif model_name == 'MambaHSIPlus':
        model = MambaHSIPlus(dataset=dataset_name)
    elif model_name == 'HSIMFormer':
        model = HSIMFormer(dataset=dataset_name)
    elif model_name == 'tkdwmaba':
        model = tkdwmaba(dataset=dataset_name)
    elif model_name == 'mambalg':
        model = MambaHSIPlus(dataset=dataset_name)

    elif model_name == 'mambahsi':
        model = mambahsi(dataset=dataset_name)

    elif model_name == 'cnn3d':
        model = cnn3d(dataset_name, patch_size)

    elif model_name == 'rssan':
        model = rssan(dataset_name, patch_size)

    elif model_name == 'ablstm':
        model = ablstm(dataset_name, patch_size)

    elif model_name == 'dffn':
        model = dffn(dataset_name, patch_size)

    elif model_name == 'speformer':
        model = speformer(dataset_name, patch_size)

    elif model_name == 'ssftt':
        model = ssftt(dataset_name, patch_size)

    elif model_name == 'gscvit':
        model = gscvit(
            dataset_name
        )




    elif model_name == 'hybridsn':
        model = hybridsn(
            dataset_name,patch_size
        )

    elif model_name == 'morphFormer':
        model = morphFormer(16, 270, 22, False, 9)

    elif model_name == 'cnn1d':
        model = cnn1d(dataset='ip',patch_size=1)
    elif model_name == 'sprn':
        model = SPRN(dataset=dataset_name)
    elif model_name == 'mscadc':
        model =MSCADC(dataset=dataset_name)
    elif model_name == 'scvit':
        model = gscvit(dataset_name)
    elif model_name == 'mim':
        model = MiM(dataset_name)
    elif model_name == 'slimamba':
        model = SliMamba(dataset_name)
    elif model_name == 'mamba3d':
        model = mamba3d(dataset_name)
    elif model_name == 'hknas3d':
        model = HKNAS_3D(dataset_name)
    elif model_name == 'cmt':
        model = CMT(dataset_name)
    elif model_name == 'cvssn':
        model = CVSSN_(dataset_name)
    elif model_name == 'cscanet':
        model = CSCANET(dataset_name)
    elif model_name == 'igssmamba':
        model = IGroupssMamba(dataset_name) # patch size 13
    elif model_name == 's2mamba':
        model = S2M(dataset_name)
    elif model_name == 'dsformer':
        model = DSFormer(dataset_name,3,2,0.8,4,128)
    else:
        raise KeyError("{} model is not supported yet".format(model_name))

    return model
