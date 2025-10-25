"""
Confidence Threshold Tuning for Parkinson's Detection

This module implements confidence threshold tuning and calibration
to improve prediction reliability and reduce false positives/negatives.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve, auc
from sklearn.calibration import calibration_curve
from typing import Dict, List, Tuple, Optional
import json


class ConfidenceTuner:
    """Confidence threshold tuning and calibration for Parkinson's detection."""
    
    def __init__(self):
        self.optimal_thresholds = {}
        self.calibration_params = {}
        
    def find_optimal_thresholds(self, predictions: List[Dict], 
                              true_labels: List[int]) -> Dict:
        """Find optimal confidence thresholds for different use cases."""
        print("🎯 Finding optimal confidence thresholds...")
        
        # Extract predictions and confidences
        pred_probs = [p['parkinson_prob'] for p in predictions]
        pred_labels = [1 if p['prediction'] == 'parkinson' else 0 for p in predictions]
        
        # Calculate precision-recall curve
        precision, recall, thresholds = precision_recall_curve(true_labels, pred_probs)
        
        # Find optimal threshold for different scenarios
        optimal_thresholds = {}
        
        # 1. Balanced threshold (precision ≈ recall)
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
        optimal_idx = np.argmax(f1_scores)
        optimal_thresholds['balanced'] = {
            'threshold': thresholds[optimal_idx],
            'precision': precision[optimal_idx],
            'recall': recall[optimal_idx],
            'f1': f1_scores[optimal_idx]
        }
        
        # 2. High precision threshold (minimize false positives)
        high_precision_idx = np.where(precision >= 0.9)[0]
        if len(high_precision_idx) > 0:
            optimal_idx = high_precision_idx[0]
            optimal_thresholds['high_precision'] = {
                'threshold': thresholds[optimal_idx],
                'precision': precision[optimal_idx],
                'recall': recall[optimal_idx],
                'f1': f1_scores[optimal_idx]
            }
        
        # 3. High recall threshold (minimize false negatives)
        high_recall_idx = np.where(recall >= 0.9)[0]
        if len(high_recall_idx) > 0:
            optimal_idx = high_recall_idx[-1]  # Last index for highest threshold
            optimal_thresholds['high_recall'] = {
                'threshold': thresholds[optimal_idx],
                'precision': precision[optimal_idx],
                'recall': recall[optimal_idx],
                'f1': f1_scores[optimal_idx]
            }
        
        # 4. Conservative threshold (high confidence required)
        conservative_idx = np.where(thresholds >= 0.8)[0]
        if len(conservative_idx) > 0:
            optimal_idx = conservative_idx[0]
            optimal_thresholds['conservative'] = {
                'threshold': thresholds[optimal_idx],
                'precision': precision[optimal_idx],
                'recall': recall[optimal_idx],
                'f1': f1_scores[optimal_idx]
            }
        
        self.optimal_thresholds = optimal_thresholds
        
        print("✅ Optimal thresholds found:")
        for scenario, metrics in optimal_thresholds.items():
            print(f"  {scenario}: threshold={metrics['threshold']:.3f}, "
                  f"precision={metrics['precision']:.3f}, recall={metrics['recall']:.3f}")
        
        return optimal_thresholds
    
    def calibrate_confidence(self, predictions: List[Dict], 
                           true_labels: List[int]) -> Dict:
        """Calibrate confidence scores using Platt scaling."""
        print("🔧 Calibrating confidence scores...")
        
        # Extract predictions and confidences
        pred_probs = [p['parkinson_prob'] for p in predictions]
        
        # Apply Platt scaling (sigmoid calibration)
        from sklearn.linear_model import LogisticRegression
        
        # Reshape for sklearn
        X = np.array(pred_probs).reshape(-1, 1)
        y = np.array(true_labels)
        
        # Fit calibration model
        calib_model = LogisticRegression()
        calib_model.fit(X, y)
        
        # Store calibration parameters
        calibration_params = {
            'intercept': calib_model.intercept_[0],
            'coefficient': calib_model.coef_[0][0],
            'method': 'platt_scaling'
        }
        
        self.calibration_params = calibration_params
        
        print("✅ Confidence calibration complete")
        print(f"  Calibration equation: P(calibrated) = 1 / (1 + exp(-({calibration_params['coefficient']:.3f} * P + {calibration_params['intercept']:.3f})))")
        
        return calibration_params
    
    def apply_threshold(self, prediction: Dict, threshold_type: str = 'balanced') -> Dict:
        """Apply confidence threshold to a prediction."""
        if threshold_type not in self.optimal_thresholds:
            raise ValueError(f"Unknown threshold type: {threshold_type}")
        
        threshold_info = self.optimal_thresholds[threshold_type]
        threshold = threshold_info['threshold']
        
        # Apply threshold
        parkinson_prob = prediction['parkinson_prob']
        
        if parkinson_prob >= threshold:
            final_prediction = 'parkinson'
            confidence_level = self._get_confidence_level(parkinson_prob)
        else:
            final_prediction = 'healthy'
            confidence_level = self._get_confidence_level(1 - parkinson_prob)
        
        return {
            'prediction': final_prediction,
            'confidence': parkinson_prob if final_prediction == 'parkinson' else 1 - parkinson_prob,
            'confidence_level': confidence_level,
            'threshold_used': threshold,
            'threshold_type': threshold_type,
            'raw_probability': parkinson_prob
        }
    
    def apply_calibration(self, prediction: Dict) -> Dict:
        """Apply confidence calibration to a prediction."""
        if not self.calibration_params:
            print("⚠️  No calibration parameters found. Run calibrate_confidence first.")
            return prediction
        
        # Apply Platt scaling
        raw_prob = prediction['parkinson_prob']
        calibrated_prob = self._platt_scaling(raw_prob)
        
        # Update prediction with calibrated probability
        calibrated_prediction = prediction.copy()
        calibrated_prediction['parkinson_prob'] = calibrated_prob
        calibrated_prediction['healthy_prob'] = 1 - calibrated_prob
        
        # Update prediction label if threshold crossed
        if calibrated_prob >= 0.5:
            calibrated_prediction['prediction'] = 'parkinson'
            calibrated_prediction['confidence'] = calibrated_prob
        else:
            calibrated_prediction['prediction'] = 'healthy'
            calibrated_prediction['confidence'] = 1 - calibrated_prob
        
        calibrated_prediction['confidence_level'] = self._get_confidence_level(calibrated_prediction['confidence'])
        calibrated_prediction['calibrated'] = True
        
        return calibrated_prediction
    
    def _platt_scaling(self, probability: float) -> float:
        """Apply Platt scaling to a probability."""
        if not self.calibration_params:
            return probability
        
        intercept = self.calibration_params['intercept']
        coefficient = self.calibration_params['coefficient']
        
        # Apply sigmoid transformation
        calibrated = 1 / (1 + np.exp(-(coefficient * probability + intercept)))
        
        return calibrated
    
    def _get_confidence_level(self, confidence: float) -> str:
        """Get confidence level description."""
        if confidence >= 0.9:
            return "Very High - Strong prediction"
        elif confidence >= 0.8:
            return "High - Good prediction"
        elif confidence >= 0.7:
            return "Medium - Moderate confidence"
        elif confidence >= 0.6:
            return "Low - Uncertain prediction"
        else:
            return "Very Low - Highly uncertain"
    
    def evaluate_thresholds(self, predictions: List[Dict], 
                          true_labels: List[int]) -> Dict:
        """Evaluate different threshold strategies."""
        print("📊 Evaluating threshold strategies...")
        
        results = {}
        
        for threshold_type in self.optimal_thresholds.keys():
            threshold_info = self.optimal_thresholds[threshold_type]
            threshold = threshold_info['threshold']
            
            # Apply threshold to all predictions
            thresholded_predictions = []
            for pred in predictions:
                thresholded = self.apply_threshold(pred, threshold_type)
                thresholded_predictions.append(thresholded)
            
            # Calculate metrics
            pred_labels = [1 if p['prediction'] == 'parkinson' else 0 for p in thresholded_predictions]
            
            # Calculate confusion matrix metrics
            tp = sum(1 for i, (pred, true) in enumerate(zip(pred_labels, true_labels)) if pred == 1 and true == 1)
            fp = sum(1 for i, (pred, true) in enumerate(zip(pred_labels, true_labels)) if pred == 1 and true == 0)
            fn = sum(1 for i, (pred, true) in enumerate(zip(pred_labels, true_labels)) if pred == 0 and true == 1)
            tn = sum(1 for i, (pred, true) in enumerate(zip(pred_labels, true_labels)) if pred == 0 and true == 0)
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            accuracy = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else 0
            
            results[threshold_type] = {
                'threshold': threshold,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'accuracy': accuracy,
                'true_positives': tp,
                'false_positives': fp,
                'false_negatives': fn,
                'true_negatives': tn
            }
        
        print("✅ Threshold evaluation complete:")
        for threshold_type, metrics in results.items():
            print(f"  {threshold_type}: F1={metrics['f1']:.3f}, "
                  f"Precision={metrics['precision']:.3f}, Recall={metrics['recall']:.3f}")
        
        return results
    
    def save_calibration(self, filepath: str) -> None:
        """Save calibration parameters to file."""
        calibration_data = {
            'optimal_thresholds': self.optimal_thresholds,
            'calibration_params': self.calibration_params
        }
        
        with open(filepath, 'w') as f:
            json.dump(calibration_data, f, indent=2)
        
        print(f"💾 Calibration parameters saved to {filepath}")
    
    def load_calibration(self, filepath: str) -> None:
        """Load calibration parameters from file."""
        with open(filepath, 'r') as f:
            calibration_data = json.load(f)
        
        self.optimal_thresholds = calibration_data['optimal_thresholds']
        self.calibration_params = calibration_data['calibration_params']
        
        print(f"📁 Calibration parameters loaded from {filepath}")


def main():
    """Test confidence tuning with sample data."""
    # Create sample predictions and labels
    sample_predictions = [
        {'prediction': 'parkinson', 'parkinson_prob': 0.8, 'healthy_prob': 0.2},
        {'prediction': 'healthy', 'parkinson_prob': 0.3, 'healthy_prob': 0.7},
        {'prediction': 'parkinson', 'parkinson_prob': 0.6, 'healthy_prob': 0.4},
        {'prediction': 'healthy', 'parkinson_prob': 0.2, 'healthy_prob': 0.8},
        {'prediction': 'parkinson', 'parkinson_prob': 0.9, 'healthy_prob': 0.1},
    ]
    
    sample_labels = [1, 0, 1, 0, 1]  # 1 = parkinson, 0 = healthy
    
    # Create tuner
    tuner = ConfidenceTuner()
    
    # Find optimal thresholds
    thresholds = tuner.find_optimal_thresholds(sample_predictions, sample_labels)
    
    # Calibrate confidence
    calibration = tuner.calibrate_confidence(sample_predictions, sample_labels)
    
    # Evaluate thresholds
    evaluation = tuner.evaluate_thresholds(sample_predictions, sample_labels)
    
    # Test threshold application
    print("\n🎯 Testing threshold application:")
    for i, pred in enumerate(sample_predictions):
        balanced_result = tuner.apply_threshold(pred, 'balanced')
        print(f"  Sample {i+1}: {pred['prediction']} -> {balanced_result['prediction']} "
              f"(confidence: {balanced_result['confidence']:.3f})")
    
    # Save calibration
    tuner.save_calibration('calibration_params.json')


if __name__ == "__main__":
    main()
