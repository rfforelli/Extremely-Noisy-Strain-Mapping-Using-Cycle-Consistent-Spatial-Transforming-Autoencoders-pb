# Extremely-Noisy-Strain-Mapping-Using-Cycle-Consistent-Spatial-Transforming-Autoencoders

A repository for distilling a cycle consistent spatial transforming auto encoder for 4D STEM crystal structure detection using quantization aware training, optimizing, and deploying to an Alveo U250 FPGA.


## Requirements
- Conda environment: `conda env create -f environment.yml`
- Vivado Design Suite 2020.1 (preferred)
- [Xilinx Runtime Library XRT](https://www.xilinx.com/products/design-tools/vitis/xrt.html#overview)
- Alveo U250 Accelerator Card (or equivalent)


## Organization
The model distillation training, conversion with hls4ml, and hardware deployment phases are split into three separate Jupyter notebooks.
- 01_Model_Distillation.ipynb
- 02_Model_Convert.ipynb
- 03_Model_Deploy.ipynb

`./codes` contains helper functions for data loading & preparation, instantiating model architectures, and deploying to the Alveo accelerator.

`./hls_models` contains built HLS models and test bench data for validating the HLS model before synthesis. 

`./models` contains trained distilled models

----------------------------------------------------------------------------------------------------------------

## Training Instructions
Distilled model architectures can be found in `./codes/distilled_model_architectures.py`

Refer to 01_Model_Distillation.ipynb for model training. Included in each model save-name is an identifier indicating training and hls4ml parameters...
- Type (standard, quantized)
- Architecture (CNN, MLP)
- Learning rate
- Data (real, simulated, simulated noisy)
- Batch norm fusing
- K-fold CV
- Optimizer
- Primary reuse factor

All compiled distilled models can be found in `./models`. 

Real and simulated datasets are downloaded via `gdown` at the beginning of each notebook (8GB & 15GB respectively). All other data is stored in this repository.

----------------------------------------------------------------------------------------------------------------

## HLS Conversion Instructions

Ensure `vivado_hls` is on your PATH before proceeding.

Refer to 02_Model_Convert.ipynb for model conversion. This notebook will compile an HLS representation of each model with [hls4ml](https://fastmachinelearning.org/hls4ml/). After compiling a model and validating the HLS model performance, `cd` to the desired model HLS project directory and run...

    vivado_hls -f build_prj.tcl "reset=0 csim=0 synth=1 cosim=0 validation=0 export=1 vsynth=0 fifo_opt=0"

Note that we have performed several resource minimization and optimizations at the HLS level so compiled projects via this method will not achieve the same latency as our pre-synthesized projects. These pre-synthesized projects are all downloadable via the 03_Model_Deploy.ipynb notebook or via the Google Drive repository linked below. Refer to `firmware/myproject.cpp`, `firmware/nnet_utils/nnet_pooling_stream.h`, `firmware/nnet_utils/nnet_conv_stream.h`, and `firmware/nnet_utils/nnet_dense_stream.h` in these precompiled projects to view our optimizations.

[Pretrained, Synthesized, & Routed HLS Models](https://drive.google.com/drive/folders/18xNN9Su-1-gx8x8yLclO6_IGLzBklOl_?usp=sharing)

----------------------------------------------------------------------------------------------------------------

## Deployment Instructions

Ensure you have an Alveo U250 (flashed with the 2020.1 XDMA) and XRT installed ([follow steps here](https://www.xilinx.com/products/boards-and-kits/alveo/package-files-archive/u250-2020-1.html))

Before deploying to hardware, you must complete place & route.

1. `cd <HLS_project_directory>`
2. `mkdir -p xclbin_files; mkdir -p xo_files`
3. `vivado -mode batch -source design.tcl`
4. `cd xclbin_files`
5. `source /opt/xilinx/xrt/setup.sh`
6. `v++ --kernel_frequency 0:400 -t hw --platform xilinx_u250_xdma_201830_2 --link ../xo_files/myproject_kernel.xo -o'myproject_kernel.xclbin' --user_ip_repo_paths ../myproject_prj/solution1/impl/ip`

Once place & route is finished, follow the 03_Model_Deploy.ipynb notebook and pass the location of your HLS project to the `NeuralNetworkOverlay` instantiation. If using a pre-synthesized/routed project, simply uncomment the download statements & execute the corresponding "Benchmark: " code block.


----------------------------------------------------------------------------------------------------------------

## Questions

Feel free to contact us wtih any questions or comments at forelliryan@gmail.com
