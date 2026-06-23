# Face-mesh derived features for diagnosis of Mild Cognitive Impairment (MCI)

To run the project, firts a conda envirement must be created using the `environment.yml` file as follows:

```bash
conda env create -f environment.yml
```

Then, create a .env file with a single variable BASE_PATH with the path to the data folder and place the .env in the root folder (along with the main.py file) 

```env
BASE_PATH=/path/to/your/data
```

Then, the conda environment must be activated:

```bash
conda activate mci
```

After that, the project can be run using the following command:

```bash
bash go.run.sh
```

Then, run all the downstream analyses by runing the go.run.sh inside the downstream_analyses folder

```bash
cd downstream_analyses
bash go.run.sh
```

Finally, run all notebooks inside the notebooks folder

# Project structure
The folder structure is as follows:

configs
- Contains the configuration files used in the go.run.sh script to run all the experiments.
- Each configuration file is a YAML file that specifies the parameters for a specific experiment.
- Un experiment is a combination of features used for training and testing MCI.

downstream_analyses
- Contains scripts to calculate post-processing analysis that have heavy computation and then we want to run only once.

notebooks
- Contains Jupyter notebooks used for data analysis and visualization of the results.
  
src
- Contains the source code of the project pipeline.

# data
 The dataset used in the paper can not be shared due to privacy issues.

