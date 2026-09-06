import json
import glob
import numpy as np

def main():
    files = glob.glob('kaggle_output/search_output/trial_*.json')
    data = [json.load(open(f)) for f in files]
    
    # Load manifest to get hyperparameters
    with open('kaggle_output/manifest.json') as f:
        manifest = json.load(f)
    
    trial_params = {t['trial']: t['hyperparameters'] for t in manifest['trials']}
    
    accs = [d['macro_accuracy'] for d in data]
    
    print(f"Total Trials Completed: {len(accs)}")
    print(f"Epochs per Trial: {data[0]['epochs_trained']}")
    print(f"Total Epochs Trained: {len(accs) * data[0]['epochs_trained']}")
    print("-" * 30)
    print("Macro Accuracy Stats:")
    print(f"  Max:  {np.max(accs)*100:.2f}%")
    print(f"  Mean: {np.mean(accs)*100:.2f}%")
    print(f"  Min:  {np.min(accs)*100:.2f}%")
    print(f"  Std:  {np.std(accs)*100:.2f}%")
    print("-" * 30)
    
    data.sort(key=lambda x: x['macro_accuracy'], reverse=True)
    print("Top 3 Trials:")
    for d in data[:3]:
        print(f"Trial {d['trial']}:")
        print(f"  Macro Accuracy: {d['macro_accuracy']*100:.2f}%")
        print(f"  Best Epoch:     {d['best_epoch']}")
        print(f"  Hyperparameters:")
        params = trial_params.get(d['trial'], {})
        for k, v in params.items():
            print(f"    {k}: {v:.6f}")
        print()

if __name__ == "__main__":
    main()
