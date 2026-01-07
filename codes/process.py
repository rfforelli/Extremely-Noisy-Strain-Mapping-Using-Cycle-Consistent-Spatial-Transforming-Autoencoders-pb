import os
import numpy as np
import h5py
import matplotlib.pyplot as plt
import math
from skimage.transform import resize
from sklearn.preprocessing import StandardScaler
import tqdm
import gdown
import tarfile
import gc

# Generate reconstruction image from predicted transformations
def post_process(predictions, y):
    base_8 = np.load('./data/base_8.npy', allow_pickle=1)
    rotation_, scale_ = predictions[:, 0:2], predictions[:, 2:]

    # Use sample base
    sample_base = base_8[:,1].reshape(256,256)
    sample_base = np.rot90(sample_base)
    scale_0 = np.multiply(sample_base.reshape(256,256),scale_[:,0].reshape(256,256))
    scale_1 = np.multiply(sample_base.reshape(256,256),scale_[:,3].reshape(256,256))

    # Compute and print right triangle
    right_tri = np.sqrt(scale_0**2+scale_1**2).reshape(256,256)
    right_tri = np.rot90(right_tri,3)
    fig,ax = plt.subplots(1,2,figsize=(20,10))
    clim=[1.59,1.65]
    ax[0].imshow(right_tri,clim=clim)
    ax[1].hist(right_tri.reshape(-1),200,range=clim)
    
    # Read the original right tri from the pytorch autoencoder
    pt_right_tri = np.load("./data/pt_reconstruction.npy")
    
    #Compute image mse
    image_mse = np.mean((pt_right_tri - right_tri)**2)
    print('image MSE: ', image_mse)
    
    #Compute image rmse
    image_rmse = math.sqrt(image_mse)
    print('image RMSE: ', image_rmse)
    
    #Compute image mae
    image_mae = np.mean(np.abs(pt_right_tri.flatten() - right_tri.flatten()))
    print('image MAE: ', image_mae)
    
    # Compute PSNR between prediction and reference triangle from PyTorch encoder
    image_psnr = calc_psnr(right_tri, pt_right_tri)
    print('image PSNR: ', image_psnr)


def plot_loss(history):
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('model accuracy')
    plt.ylabel('loss')
    plt.xlabel('epoch')
    plt.legend(['train', 'val'], loc='upper left')
    
# Load diffraction images (real data)
def load_diffraction_data(DIR):
    img = np.load(DIR)
    img = np.transpose(img,(2,3,0,1))
    data_r = np.copy(img)
    data_r[data_r>1e3]=1e3
    min_ = np.min(data_r)
    max_ = np.max(data_r)

    data_r = 1.0*(data_r-min_)/(max_-min_)
    data_r = data_r.reshape(-1,1,124,124)
    data_r_cut = data_r[:,:,2:122,2:122]
    data_r_cut = data_r_cut.reshape(256,256,120,120)
    data_r_cut = np.rot90(data_r_cut)
    X = data_r_cut.reshape(-1, 120,120)
    return X
    
# Load teacher model predictions
def load_target_data(DIR):
    dataset_h5 = h5py.File(DIR,'r+')
    rots = np.array(dataset_h5['rotation'])
    scal = np.array(dataset_h5['scale'])
    y = np.concatenate((rots, scal), axis=1)

    y_scaler = StandardScaler()
    y_scaled = y_scaler.fit_transform(y)
    return y, y_scaled, y_scaler

# Calculate reconstructed image PSNR
def calc_psnr(y, y_target):
    y *= (255.0/y.max())
    y_target *= (255.0/y_target.max())
    mse = np.mean((y - y_target) ** 2)
    if mse == 0:
        return 100
    PIXEL_MAX = 255.0
    return 20 * math.log10(PIXEL_MAX / math.sqrt(mse))

# Load simulated diffraction images
def load_simulated_diffraction_data(DIR):
    f = h5py.File(DIR,'r')
    op4d = f['output4D']
    op4d = op4d[:,:,28:228,28:228]
    op4d = np.transpose(op4d, (1, 0, 3, 2))
    f.close()
    op4d = op4d.reshape(-1,200,200)

    # Change data range
    X = 1e5*op4d/4
    
    #Resize images to work w/ CNN
    X_small = np.zeros((X.shape[0],) + (120,120))
    for i in range(X.shape[0]):
        X_small[i] = resize(X[i], (120, 120), anti_aliasing=False)
    
    X_scaler = StandardScaler()
    X_scaled = X_scaler.fit_transform(X_small.reshape(65536,-1))
    X_scaled = X_scaled.reshape(-1,120,120)
    return X_small, X_scaled, X_scaler

# Load teacher model predictions on simulated data
def load_simulated_target_data(DIR):
    dataset_h5 = h5py.File(DIR,'r+')
    rots = np.array(dataset_h5['rotation'])
    scal_shear = np.array(dataset_h5['scale_shear'])
    y = np.concatenate((rots, scal_shear), axis=1)

    y_scaler = StandardScaler()
    y_scaled = y_scaler.fit_transform(y)
    return y, y_scaled, y_scaler

def print_img(matrix, title="Label"):
    plt.imshow(matrix, cmap='magma', clim=[0,1])
    plt.title(title)
    plt.show()
    
# Generate image from predicted transformations on simulated data
def post_process_simulated(predictions, y):
    
    #Compute image mse
    mse = np.mean((y - predictions)**2)
    print('MSE: ', mse)
    
    rotation_, scale_shear_ = predictions[:, 0:2], predictions[:, 2:]
    fig,ax = plt.subplots(2,2,figsize = (10,10))
    ax[0][0].imshow(rotation_[:,0].reshape(256,256),cmap='RdBu_r')
    ax[0][1].imshow(rotation_[:,1].reshape(256,256),cmap='RdBu_r')
    ax[1][0].hist(rotation_[:,0].reshape(-1),200);
    ax[1][1].hist(rotation_[:,1].reshape(-1),200);
    
    fig,ax = plt.subplots(2,4,figsize = (20,10))
    ax[0][0].imshow(scale_shear_[:,0].reshape(256,256),cmap='RdBu_r')
    ax[0][1].imshow(scale_shear_[:,1].reshape(256,256),cmap='RdBu_r')
    ax[0][2].imshow(scale_shear_[:,2].reshape(256,256),cmap='RdBu_r')
    ax[0][3].imshow(scale_shear_[:,3].reshape(256,256),cmap='RdBu_r')
    ax[1][0].hist(scale_shear_[:,0].reshape(-1),200);
    ax[1][1].hist(scale_shear_[:,1].reshape(-1),200);
    ax[1][2].hist(scale_shear_[:,2].reshape(-1),200);
    ax[1][3].hist(scale_shear_[:,3].reshape(-1),200);
    
def print_dict(d, indent=0):
    align = 20
    for key, value in d.items():
        print('  ' * indent + str(key), end='')
        if isinstance(value, dict):
            print()
            print_dict(value, indent+1)
        else:
            print(':' + ' ' * (20 - len(key) - 2 * indent) + str(value))  

def hls_model_down(MODEL, URL): 
    MODEL_tar = f"./hls_models/{MODEL}.tar"
    gdown.download(URL, MODEL_tar, quiet=False)
    with tarfile.open(MODEL_tar, 'r') as tar:
        tar.extractall()
    if os.path.exists(MODEL_tar):
        os.remove(MODEL_tar)    
    os.system(f"mv {MODEL} ./hls_models/{MODEL}")

# Introduce noise to simulated diffraction image dataset
def load_noisy_simulated_diffraction_data(DIR):
    f = h5py.File(DIR,'r')
    op4d = f['output4D']
    op4d = op4d[:,:,28:228,28:228]
    op4d = np.transpose(op4d, (1, 0, 3, 2))
    f.close()
    op4d = op4d.reshape(-1,200,200)

    noisy_data = np.zeros([65536,200,200])
    im=np.zeros([200,200])
    w_bg = 0.25
    counts_per_probe = 1e5
    for i in range(65536):
        test_img = np.copy(op4d[i])
        qx = np.fft.fftfreq( im.shape[0], d = 1)
        qy = np.fft.fftfreq( im.shape[1], d = 1)
        qya, qxa = np.meshgrid(qy, qx)
        qxa = np.fft.fftshift(qxa)
        qya = np.fft.fftshift(qya)
        qra2 = qxa**2 + qya**2
        im_bg = 1./( 1 + qra2 / 1e-2**2 )
        im_bg = im_bg / np.sum(im_bg)
        int_comb = test_img * (1 - w_bg) + im_bg * w_bg
        int_noisy = np.random.poisson(int_comb * counts_per_probe) / counts_per_probe
        int_noisy = int_noisy*1e5/4
        noisy_data[i] = int_noisy
    del op4d
    gc.collect()
    noisy_data = noisy_data.reshape(-1,200,200)

    # Change data range
    noisy_data = 1e5*noisy_data/4

    # #Resize images to work w/ CNN
    X_small = np.zeros((noisy_data.shape[0],) + (120,120))
    for i in range(noisy_data.shape[0]):
        X_small[i] = resize(noisy_data[i], (120, 120), anti_aliasing=False)

    del noisy_data
    gc.collect()
        
    X_scaler = StandardScaler()
    X_scaled = X_scaler.fit_transform(X_small.reshape(65536,-1))
    X_scaled = X_scaled.reshape(-1,120,120)
    return X_small, X_scaled, X_scaler