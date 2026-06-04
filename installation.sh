conda create -n tadlib python=3.9.21 -y
conda activate tadlib
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
pip config list   # 应出现 index-url 行

pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
pip install numpy==1.26.0 pandas openpyxl matplotlib seaborn scikit-learn scipy imageio pyyaml joblib opencv-python ultralytics einops moviepy 
pip uninstall ninja -y
pip install ninja
pip install uvicorn fastapi

cd packages

cd causal-conv1d
python setup.py install
cd ..

cd mamba
python setup.py install
cd ..

cd nms_1d_cpu
python setup.py install
cd ..

cd timm
pip install -e .
cd ..
cp -r timm $CONDA_PREFIX/lib/python3.9/site-packages/

cd ..