import os
import json
import shutil
import logging
from datetime import datetime

logger = logging.getLogger("ModelRegistry")

class ModelRegistry:
    def __init__(self, registry_root="models/model_registry"):
        self.registry_root = registry_root
        self.metadata_file = os.path.join(self.registry_root, "metadata.json")
        self._ensure_registry()

    def _ensure_registry(self):
        """Ensure registry directory and metadata exist."""
        if not os.path.exists(self.registry_root):
            os.makedirs(self.registry_root)
            logger.info(f"Created registry at {self.registry_root}")
        
        if not os.path.exists(self.metadata_file):
            self._save_metadata({"latest_version": None, "versions": []})

    def _load_metadata(self):
        with open(self.metadata_file, 'r') as f:
            return json.load(f)

    def _save_metadata(self, data):
        with open(self.metadata_file, 'w') as f:
            json.dump(data, f, indent=4)

    def get_latest_version(self):
        """Return the latest version string (e.g. 'v1.0.5') or None."""
        meta = self._load_metadata()
        return meta.get("latest_version")

    def get_latest_model_path(self):
        """Return the absolute path to the latest model directory."""
        v = self.get_latest_version()
        if not v:
            return None
        return os.path.join(self.registry_root, v)

    def register_new_version(self, model_objects):
        """
        Save new models as the next version.
        model_objects: dict of {filename: object} to save via joblib
        """
        import joblib
        
        meta = self._load_metadata()
        current_v = meta.get("latest_version")
        
        # Determine next version
        if not current_v:
            next_v = "v1.0.0"
        else:
            # Parse v1.0.X
            try:
                major, minor, patch = map(int, current_v.lstrip('v').split('.'))
                next_v = f"v{major}.{minor}.{patch + 1}"
            except ValueError:
                # Fallback if versioning is weird
                next_v = f"{current_v}_new"

        # Create Directory
        version_dir = os.path.join(self.registry_root, next_v)
        os.makedirs(version_dir, exist_ok=True)
        
        # Save Models
        for filename, model_obj in model_objects.items():
            path = os.path.join(version_dir, filename)
            joblib.dump(model_obj, path)
        
        # Update Metadata
        meta["latest_version"] = next_v
        meta["versions"].append({
            "version": next_v,
            "timestamp": datetime.now().isoformat(),
            "path": version_dir
        })
        self._save_metadata(meta)
        
        logger.info(f"Registered new model version: {next_v}")
        return next_v
