#!/usr/bin/env python3
"""
Quick start script for Yelp Review AI System
Runs a simple demo to showcase the system capabilities
"""

import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

async def main():
    """Run a quick demo of the system."""
    print("🚀 Yelp Review AI System - Quick Start Demo")
    print("=" * 50)
    
    try:
        # Import after path setup
        from src.experiments.experiment_orchestrator import run_orchestrated_experiments
        
        print("📊 Running quick demo with 5 sample reviews...")
        print("🔄 This will test zero-shot prompting...")
        
        # Run minimal experiment
        result = await run_orchestrated_experiments(
            experiment_name="quick_start_demo",
            experiment_types=["zero_shot"],
            sample_size=5,
            validate_first=True,
            generate_reports=False
        )
        
        print("\n✅ Demo completed successfully!")
        print(f"📈 Results: {result.status.value}")
        
        if hasattr(result, 'experiments') and result.experiments:
            exp = result.experiments[0]
            if hasattr(exp, 'results'):
                accuracy = exp.results.get('accuracy', 'N/A')
                json_compliance = exp.results.get('json_compliance_rate', 'N/A')
                print(f"🎯 Accuracy: {accuracy}")
                print(f"📋 JSON Compliance: {json_compliance}")
        
        print("\n🎉 System is working correctly!")
        print("📖 See README.md for full usage instructions")
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("💡 Make sure you've installed dependencies: pip install -e .")
        return 1
        
    except Exception as e:
        print(f"❌ Error running demo: {e}")
        print("💡 Make sure LM Studio is running with Qwen3-8B model")
        print("💡 Check your .env configuration")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(asyncio.run(main()))