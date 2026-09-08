import os
import sys
import pandas as pd
from collections import defaultdict, Counter

sys.path.append('src')
from cuhkx.data import discover_dataset, load_tables

def main():
    os.makedirs('artifacts/clip_graph', exist_ok=True)
    paths = discover_dataset()
    train, test, _ = load_tables(paths)
    
    with open('artifacts/clip_graph/clip_stats.txt', 'w') as f:
        f.write("CLIP STATISTICS\n=================\n\n")
        
        for name, df in [("Train", train), ("Test", test)]:
            f.write(f"--- {name} ---\n")
            f.write(f"QA rows: {len(df)}\n")
            
            unique_paths = df['path'].nunique()
            f.write(f"Unique paths/clips: {unique_paths}\n")
            
            questions_per_clip = df.groupby('path').size()
            f.write(f"Questions per clip - Mean: {questions_per_clip.mean():.2f}, Max: {questions_per_clip.max()}, Min: {questions_per_clip.min()}\n")
            
            f.write("\nCategory Distribution:\n")
            for cat, count in df['category'].value_counts().items():
                f.write(f"  {cat}: {count}\n")
                
            f.write("\nSource/Category Distribution:\n")
            src_cat = df.groupby(['source', 'category']).size()
            for (src, cat), count in src_cat.items():
                f.write(f"  {src} - {cat}: {count}\n")
                
            f.write("\nCategories appearing together within clips:\n")
            cat_combinations = df.groupby('path')['category'].apply(lambda x: tuple(sorted(set(x))))
            for combo, count in cat_combinations.value_counts().items():
                f.write(f"  {combo}: {count} clips\n")
            
            qa_id_prefixes = df.groupby('path')['qa_id'].apply(lambda x: len(set([str(q).split('_')[0] for q in x])))
            ambiguous = qa_id_prefixes[qa_id_prefixes > 1]
            f.write(f"\nPaths with multiple QA ID prefixes (ambiguous?): {len(ambiguous)}\n")
            for p, count in ambiguous.items():
                f.write(f"  {p}: {count} prefixes\n")
                
            f.write("\n\n")
    print("Done")

if __name__ == '__main__':
    main()
