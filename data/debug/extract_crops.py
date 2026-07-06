import json
import os
from pathlib import Path
from PIL import Image

def main():
    gt_json_path = Path(r"C:\Users\delevetta\PDLay\vlm_layout_pipeline\data\json_normalized\A_Abnormal_Psychology_13th_PDF__Ch_01_Abnormal_Psych_3rd__a5c05c394e__page_0001.gt.json")
    png_path = Path(r"C:\Users\delevetta\PDLay\vlm_layout_pipeline\data\annotation\labelme_dataset\A_Abnormal_Psychology_13th_PDF__Ch_01_Abnormal_Psych_3rd__a5c05c394e__page_0001.png")
    
    output_dir = Path(r"C:\Users\delevetta\.gemini\antigravity\brain\dfb78492-88ac-4f39-9b28-03ccd2846741\crops")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading GT JSON: {gt_json_path}")
    with open(gt_json_path, "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    print(f"Opening PNG: {png_path}")
    img_pil = Image.open(png_path)
    w_img, h_img = img_pil.size
    print(f"Image size: {w_img}x{h_img}")

    padding = 4
    regions = sorted(gt_data.get("regions", []), key=lambda r: r.get("reading_order", 0))

    crops_info = []

    for r in regions:
        reading_order = r.get("reading_order", 999)
        label = r.get("label", "text")
        
        # Sort fragments by order
        fragments = sorted(r.get("fragments", []), key=lambda f: f.get("order", 0))
        
        for idx, frag in enumerate(fragments):
            bbox = frag.get("bbox")
            if not bbox:
                continue

            x0 = max(0, int(bbox[0]) - padding)
            y0 = max(0, int(bbox[1]) - padding)
            x1 = min(w_img, int(bbox[2]) + padding)
            y1 = min(h_img, int(bbox[3]) + padding)

            if (x1 - x0) < 8 or (y1 - y0) < 8:
                print(f"Skipping tiny crop for region {reading_order} fragment {idx}")
                continue

            crop = img_pil.crop((x0, y0, x1, y1))
            filename = f"crop_region_{reading_order:02d}_{label}_{idx}.png"
            dest_path = output_dir / filename
            crop.save(dest_path)
            
            crop_info = {
                "reading_order": reading_order,
                "label": label,
                "fragment_index": idx,
                "bbox": bbox,
                "crop_coords": [x0, y0, x1, y1],
                "filename": filename,
                "path": str(dest_path)
            }
            crops_info.append(crop_info)
            print(f"Saved: {filename}")

    info_path = output_dir / "crops_info.json"
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(crops_info, f, indent=2)
    print("Done generating crops!")

if __name__ == "__main__":
    main()
