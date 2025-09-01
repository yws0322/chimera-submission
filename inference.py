"""
Clinical Ensemble Inference for CHIMERA Prostate Cancer Survival Prediction

This inference script follows the exact CHIMERA baseline format and uses an ensemble
of 60 trained clinical models to predict time to biochemical recurrence.
"""

from pathlib import Path
import json
import pandas as pd
import torch
import warnings

from mlp_model import MLPSurvival, SurvivalNet

warnings.filterwarnings('ignore')

INPUT_PATH = Path("/input")
OUTPUT_PATH = Path("/output")

def preprocess_categorical_features(data):
    """Preprocess categorical features exactly as during training"""
    processed_item = data.copy()

    if 'earlier_therapy' in processed_item:
        therapy = processed_item['earlier_therapy']
        processed_item['earlier_therapy_none'] = 1 if therapy == 'none' else 0
        processed_item['earlier_therapy_cryo'] = 1 if therapy == 'radiotherapy + cryotherapy' else 0
        processed_item['earlier_therapy_hormones'] = 1 if therapy == 'radiotherapy + hormones' else 0

    if 'positive_lymph_nodes' in processed_item:
        lymph_nodes = str(processed_item['positive_lymph_nodes'])
        processed_item['positive_lymph_nodes_x'] = 1 if lymph_nodes == 'x' else 0
        processed_item['positive_lymph_nodes_0'] = 1 if lymph_nodes in ['0', '0.0'] else 0
        processed_item['positive_lymph_nodes_1'] = 1 if lymph_nodes in ['1', '1.0'] else 0

    if 'pT_stage' in processed_item:
        pT_stage = str(processed_item['pT_stage'])
        numeric_part = ''.join(filter(str.isdigit, pT_stage))
        processed_item['pT_stage'] = int(numeric_part) if numeric_part else 0

    return processed_item

def convert_to_numerical(df):
    """Convert object columns to numerical values"""
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.fillna(0)
    return df

class MLPPredictor():
    def __init__(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    def predict(self, clinical_features):
        processed_features = self._preprocess_clinical_data(clinical_features)
        X = pd.DataFrame([processed_features])

        checkpoint = torch.load('/opt/app/model/mlp.pth', map_location=self.device, weights_only=False)
            
        mlp_model = MLPSurvival(
            num_bins=checkpoint['num_bins'], 
            device='cpu', 
            epochs=1  # We're not training
        )
                
        mlp_model.model_ = SurvivalNet(
            input_dim=checkpoint['input_dim'], 
            num_time_bins=checkpoint['num_bins']
        ).to('cpu')
                
        mlp_model.model_.load_state_dict(checkpoint['model_state_dict'])
        mlp_model.scaler_ = checkpoint['scaler']
    
        pred = - mlp_model.predict_risk_score(X).tolist()[0]
        
        return pred
        
    def _preprocess_clinical_data(self, clinical_features):
        """
        Preprocess clinical data using exact same pipeline as training
        
        Args:
            clinical_features: Dictionary containing clinical data
            
        Returns:
            dict: Processed features as dictionary for DataFrame conversion
        """
        # Convert to DataFrame for easier processing
        processed_data = preprocess_categorical_features(clinical_features)
        
        df = pd.DataFrame([processed_data])
        
        # Convert to numerical
        df = convert_to_numerical(df)
        
        # Drop non-feature columns (same as training)
        cols_to_drop = ['earlier_therapy', 'positive_lymph_nodes', 'patient_id', 'BCR', 'time_to_follow-up/BCR']
        df = df.drop(columns=cols_to_drop, errors='ignore')
         
        # Ensure all expected features are present with default values if missing
        expected_features = self._get_expected_features()
        for feature in expected_features:
            if feature not in df.columns:
                df[feature] = 0.0  # Default value for missing features
                print(f"  - Added default value for missing expected feature '{feature}': 0.0")
        
        # Ensure feature order matches training (alphabetical order typically)
        df = df.reindex(sorted(df.columns), axis=1)
        print(sorted(df.columns))
        print(df.columns.tolist())
        print(f"Preprocessed features shape: {df.shape}")
        print(f"Feature columns: {list(df.columns)}")
        
        # Return as dictionary for DataFrame creation
        return df.iloc[0].to_dict()
    
    def _get_expected_features(self):
        """
        Return list of expected features based on typical training data
        This includes RCS features and other common clinical features
        """
        # Base clinical features (after preprocessing and dropping non-feature columns)
        base_features = [
            'age_at_prostatectomy', 'primary_gleason', 'secondary_gleason', 'tertiary_gleason',
            'ISUP', 'pre_operative_PSA', 'pT_stage', 'capsular_penetration', 
            'positive_surgical_margins', 'invasion_seminal_vesicles', 'lymphovascular_invasion',
            'earlier_therapy_none', 'earlier_therapy_cryo', 'earlier_therapy_hormones',
            'positive_lymph_nodes_x', 'positive_lymph_nodes_0', 'positive_lymph_nodes_1', 'BCR_PSA'
        ]
        
        return base_features

# Initialize global predictor
predictor = MLPPredictor()

def run():
    """Main entry point - follows baseline CHIMERA format exactly"""
    # The key is a tuple of the slugs of the input sockets
    interface_key = get_interface_key()
    
    # Lookup the handler for this particular set of sockets (i.e. the interface)
    handler = {
        (
            "axial-adc-prostate-mri",
            "axial-t2-prostate-mri", 
            "chimera-clinical-data-of-prostate-cancer-patients",
            "prostate-tissue-mask-for-axial-t2-prostate-mri",
            "prostatectomy-tissue-mask",
            "prostatectomy-tissue-whole-slide-image",
            "transverse-hbv-prostate-mri",
        ): interf0_handler,
        (
            "axial-adc-prostate-mri",
            "axial-t2-prostate-mri",
            "chimera-clinical-data-of-prostate-cancer-patients",
            "prostate-tissue-mask-for-axial-t2-prostate-mri",
            "prostatectomy-tissue-mask",
            "prostatectomy-tissue-whole-slide-image",
            "prostatectomy-tissue-whole-slide-image-1",
            "prostatectomy-tissue-whole-slide-image-1-2",
            "transverse-hbv-prostate-mri",
        ): interf1_handler,
        (
            "axial-adc-prostate-mri",
            "axial-t2-prostate-mri",
            "chimera-clinical-data-of-prostate-cancer-patients",
            "prostate-tissue-mask-for-axial-t2-prostate-mri",
            "prostatectomy-tissue-mask",
            "prostatectomy-tissue-whole-slide-image",
            "prostatectomy-tissue-whole-slide-image-1",
            "prostatectomy-tissue-whole-slide-image-1-2",
            "prostatectomy-tissue-whole-slide-image-2",
            "prostatectomy-tissue-whole-slide-image-2-2",
            "transverse-hbv-prostate-mri",
        ): interf2_handler,
        (
            "axial-adc-prostate-mri",
            "axial-t2-prostate-mri",
            "chimera-clinical-data-of-prostate-cancer-patients",
            "prostate-tissue-mask-for-axial-t2-prostate-mri",
            "prostatectomy-tissue-mask",
            "prostatectomy-tissue-whole-slide-image",
            "prostatectomy-tissue-whole-slide-image-1",
            "prostatectomy-tissue-whole-slide-image-1-2",
            "prostatectomy-tissue-whole-slide-image-2",
            "prostatectomy-tissue-whole-slide-image-2-2",
            "prostatectomy-tissue-whole-slide-image-3",
            "prostatectomy-tissue-whole-slide-image-3-2",
            "transverse-hbv-prostate-mri",
        ): interf3_handler,
        (
            "axial-adc-prostate-mri",
            "axial-t2-prostate-mri",
            "chimera-clinical-data-of-prostate-cancer-patients",
            "prostate-tissue-mask-for-axial-t2-prostate-mri",
            "prostatectomy-tissue-mask",
            "prostatectomy-tissue-whole-slide-image",
            "prostatectomy-tissue-whole-slide-image-1",
            "prostatectomy-tissue-whole-slide-image-1-2",
            "prostatectomy-tissue-whole-slide-image-2",
            "prostatectomy-tissue-whole-slide-image-2-2",
            "prostatectomy-tissue-whole-slide-image-3",
            "prostatectomy-tissue-whole-slide-image-3-2",
            "prostatectomy-tissue-whole-slide-image-4",
            "prostatectomy-tissue-whole-slide-image-4-2",
            "transverse-hbv-prostate-mri",
        ): interf4_handler,
        (
            "axial-adc-prostate-mri",
            "axial-t2-prostate-mri",
            "chimera-clinical-data-of-prostate-cancer-patients",
            "prostate-tissue-mask-for-axial-t2-prostate-mri",
            "prostatectomy-tissue-mask",
            "prostatectomy-tissue-whole-slide-image",
            "prostatectomy-tissue-whole-slide-image-1",
            "prostatectomy-tissue-whole-slide-image-1-2",
            "prostatectomy-tissue-whole-slide-image-2",
            "prostatectomy-tissue-whole-slide-image-2-2",
            "prostatectomy-tissue-whole-slide-image-3",
            "prostatectomy-tissue-whole-slide-image-3-2",
            "prostatectomy-tissue-whole-slide-image-4",
            "prostatectomy-tissue-whole-slide-image-4-2",
            "prostatectomy-tissue-whole-slide-image-5",
            "prostatectomy-tissue-whole-slide-image-5-2",
            "transverse-hbv-prostate-mri",
        ): interf5_handler,
        (
            "axial-adc-prostate-mri",
            "axial-t2-prostate-mri",
            "chimera-clinical-data-of-prostate-cancer-patients",
            "prostate-tissue-mask-for-axial-t2-prostate-mri",
            "prostatectomy-tissue-mask",
            "prostatectomy-tissue-whole-slide-image",
            "prostatectomy-tissue-whole-slide-image-1",
            "prostatectomy-tissue-whole-slide-image-1-2",
            "prostatectomy-tissue-whole-slide-image-2",
            "prostatectomy-tissue-whole-slide-image-2-2",
            "prostatectomy-tissue-whole-slide-image-3",
            "prostatectomy-tissue-whole-slide-image-3-2",
            "prostatectomy-tissue-whole-slide-image-4",
            "prostatectomy-tissue-whole-slide-image-4-2",
            "prostatectomy-tissue-whole-slide-image-5",
            "prostatectomy-tissue-whole-slide-image-5-2",
            "prostatectomy-tissue-whole-slide-image-6",
            "prostatectomy-tissue-whole-slide-image-6-2",
            "transverse-hbv-prostate-mri",
        ): interf6_handler,
        (
            "axial-adc-prostate-mri",
            "axial-t2-prostate-mri",
            "chimera-clinical-data-of-prostate-cancer-patients",
            "prostate-tissue-mask-for-axial-t2-prostate-mri",
            "prostatectomy-tissue-mask",
            "prostatectomy-tissue-whole-slide-image",
            "prostatectomy-tissue-whole-slide-image-1",
            "prostatectomy-tissue-whole-slide-image-1-2",
            "prostatectomy-tissue-whole-slide-image-2",
            "prostatectomy-tissue-whole-slide-image-2-2",
            "prostatectomy-tissue-whole-slide-image-3",
            "prostatectomy-tissue-whole-slide-image-3-2",
            "prostatectomy-tissue-whole-slide-image-4",
            "prostatectomy-tissue-whole-slide-image-4-2",
            "prostatectomy-tissue-whole-slide-image-5",
            "prostatectomy-tissue-whole-slide-image-5-2",
            "prostatectomy-tissue-whole-slide-image-6",
            "prostatectomy-tissue-whole-slide-image-6-2",
            "prostatectomy-tissue-whole-slide-image-7",
            "prostatectomy-tissue-whole-slide-image-7-2",
            "transverse-hbv-prostate-mri",
        ): interf7_handler,
        (
            "axial-adc-prostate-mri",
            "axial-t2-prostate-mri",
            "chimera-clinical-data-of-prostate-cancer-patients",
            "prostate-tissue-mask-for-axial-t2-prostate-mri",
            "prostatectomy-tissue-mask",
            "prostatectomy-tissue-whole-slide-image",
            "prostatectomy-tissue-whole-slide-image-1",
            "prostatectomy-tissue-whole-slide-image-1-2",
            "prostatectomy-tissue-whole-slide-image-2",
            "prostatectomy-tissue-whole-slide-image-2-2",
            "prostatectomy-tissue-whole-slide-image-3",
            "prostatectomy-tissue-whole-slide-image-3-2",
            "prostatectomy-tissue-whole-slide-image-4",
            "prostatectomy-tissue-whole-slide-image-4-2",
            "prostatectomy-tissue-whole-slide-image-5",
            "prostatectomy-tissue-whole-slide-image-5-2",
            "prostatectomy-tissue-whole-slide-image-6",
            "prostatectomy-tissue-whole-slide-image-6-2",
            "prostatectomy-tissue-whole-slide-image-7",
            "prostatectomy-tissue-whole-slide-image-7-2",
            "prostatectomy-tissue-whole-slide-image-8",
            "prostatectomy-tissue-whole-slide-image-8-2",
            "transverse-hbv-prostate-mri",
        ): interf8_handler,
        (
            "axial-adc-prostate-mri",
            "axial-t2-prostate-mri",
            "chimera-clinical-data-of-prostate-cancer-patients",
            "prostate-tissue-mask-for-axial-t2-prostate-mri",
            "prostatectomy-tissue-mask",
            "prostatectomy-tissue-whole-slide-image",
            "prostatectomy-tissue-whole-slide-image-1",
            "prostatectomy-tissue-whole-slide-image-1-2",
            "prostatectomy-tissue-whole-slide-image-2",
            "prostatectomy-tissue-whole-slide-image-2-2",
            "prostatectomy-tissue-whole-slide-image-3",
            "prostatectomy-tissue-whole-slide-image-3-2",
            "prostatectomy-tissue-whole-slide-image-4",
            "prostatectomy-tissue-whole-slide-image-4-2",
            "prostatectomy-tissue-whole-slide-image-5",
            "prostatectomy-tissue-whole-slide-image-5-2",
            "prostatectomy-tissue-whole-slide-image-6",
            "prostatectomy-tissue-whole-slide-image-6-2",
            "prostatectomy-tissue-whole-slide-image-7",
            "prostatectomy-tissue-whole-slide-image-7-2",
            "prostatectomy-tissue-whole-slide-image-8",
            "prostatectomy-tissue-whole-slide-image-8-2",
            "prostatectomy-tissue-whole-slide-image-9",
            "prostatectomy-tissue-whole-slide-image-9-2",
            "transverse-hbv-prostate-mri",
        ): interf9_handler,
    }[interface_key]
    
    # Call the handler
    return handler()

def clinical_handler():
    """Common handler for all interfaces that uses clinical ensemble"""
    # Read the clinical data input
    input_chimera_clinical_data_of_prostate_cancer_patients = load_json_file(
        location=INPUT_PATH / "chimera-clinical-data-of-prostate-cancer-patients.json",
    )
    
    # Process the inputs: any way you'd like
    _show_torch_cuda_info()
    
    # Debug: Print information about loaded data
    print("=+=" * 10)
    print("Clinical Ensemble Processing:")
    print(f"Clinical data keys: {list(input_chimera_clinical_data_of_prostate_cancer_patients.keys()) if input_chimera_clinical_data_of_prostate_cancer_patients else 'None'}")
    print("=+=" * 10)
    
    # Make prediction using clinical ensemble
    if input_chimera_clinical_data_of_prostate_cancer_patients and predictor is not None:
        output_time_to_biochemical_recurrence_for_prostate_cancer = predictor.predict(
            input_chimera_clinical_data_of_prostate_cancer_patients
        )

    # Save your output
    write_json_file(
        location=OUTPUT_PATH / "time-to-biochemical-recurrence-for-prostate-cancer-months.json",
        content=output_time_to_biochemical_recurrence_for_prostate_cancer,
    )
    
    return 0

# All interface handlers use the same clinical handler
def interf0_handler():
    return clinical_handler()

def interf1_handler():
    return clinical_handler()

def interf2_handler():
    return clinical_handler()

def interf3_handler():
    return clinical_handler()

def interf4_handler():
    return clinical_handler()

def interf5_handler():
    return clinical_handler()

def interf6_handler():
    return clinical_handler()

def interf7_handler():
    return clinical_handler()

def interf8_handler():
    return clinical_handler()

def interf9_handler():
    return clinical_handler()

def get_interface_key():
    """Get interface key from inputs.json - exact copy from baseline"""
    # The inputs.json is a system generated file that contains information about
    # the inputs that interface with the algorithm
    inputs = load_json_file(
        location=INPUT_PATH / "inputs.json",
    )
    socket_slugs = [sv["interface"]["slug"] for sv in inputs]
    return tuple(sorted(socket_slugs))

def load_json_file(*, location):
    """Load JSON file - exact copy from baseline"""
    # Reads a json file
    with open(location, "r") as f:
        return json.loads(f.read())

def write_json_file(*, location, content):
    """Write JSON file - exact copy from baseline"""
    # Writes a json file
    with open(location, "w") as f:
        f.write(json.dumps(content, indent=4))

def _show_torch_cuda_info():
    """Show PyTorch CUDA info - exact copy from baseline"""
    import torch
    
    print("=+=" * 10)
    print("Collecting Torch CUDA information")
    print(f"Torch CUDA is available: {(available := torch.cuda.is_available())}")
    if available:
        print(f"\tnumber of devices: {torch.cuda.device_count()}")
        print(f"\tcurrent device: { (current_device := torch.cuda.current_device())}")
        print(f"\tproperties: {torch.cuda.get_device_properties(current_device)}")
    print("=+=" * 10)

if __name__ == "__main__":
    raise SystemExit(run())