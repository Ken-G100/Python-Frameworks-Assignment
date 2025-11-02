import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter
import re
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("🦠 CORD-19 COVID-19 Research Analysis")
print("=" * 50)

# Part 1: Data Loading and Basic Exploration
def load_and_explore_data():
    """Load the CORD-19 metadata and perform initial exploration"""
    print("\n📊 PART 1: DATA LOADING AND BASIC EXPLORATION")
    print("-" * 50)
    
    try:
        # Load the metadata.csv file
        print("📁 Loading metadata.csv...")
        df = pd.read_csv('metadata.csv', low_memory=False)
        
        print("✅ Dataset loaded successfully!")
        print(f"Dataset shape: {df.shape}")
        
        # Display first few rows
        print("\n🔍 First 5 rows of the dataset:")
        display(df.head())
        
        # Basic information about the dataset
        print("\n📋 Dataset Info:")
        df.info()
        
        # Check for missing values
        print("\n🔎 Missing Values Summary:")
        missing_data = df.isnull().sum()
        missing_percent = (missing_data / len(df)) * 100
        
        missing_summary = pd.DataFrame({
            'Missing Count': missing_data,
            'Missing Percentage': missing_percent
        }).sort_values('Missing Count', ascending=False)
        
        print(missing_summary.head(10))
        
        return df
        
    except FileNotFoundError:
        print("❌ Error: metadata.csv file not found!")
        print("Please download the file from: https://www.kaggle.com/allen-institute-for-ai/CORD-19-research-challenge")
        return None
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return None

def basic_data_exploration(df):
    """Perform basic data exploration"""
    print("\n📈 BASIC DATA EXPLORATION")
    print("-" * 40)
    
    # DataFrame dimensions
    print(f"📏 DataFrame Dimensions: {df.shape[0]} rows, {df.shape[1]} columns")
    
    # Data types
    print("\n🔧 Data Types:")
    print(df.dtypes.value_counts())
    
    # Basic statistics for numerical columns
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    if len(numerical_cols) > 0:
        print(f"\n📊 Basic Statistics for {len(numerical_cols)} Numerical Columns:")
        print(df[numerical_cols].describe())
    
    # Important columns to check
    important_cols = ['title', 'abstract', 'journal', 'publish_time', 'authors']
    print(f"\n🎯 Important Columns Check:")
    for col in important_cols:
        if col in df.columns:
            non_null = df[col].notna().sum()
            print(f"   {col}: {non_null}/{len(df)} ({non_null/len(df)*100:.1f}%) non-null")

# Part 2: Data Cleaning and Preparation
def clean_and_prepare_data(df):
    """Clean and prepare the data for analysis"""
    print("\n🧹 PART 2: DATA CLEANING AND PREPARATION")
    print("-" * 50)
    
    # Create a copy for cleaning
    df_clean = df.copy()
    
    # Handle missing data
    print("\n🔍 Handling Missing Data...")
    
    # Identify columns with too many missing values (>80%)
    missing_threshold = 0.8
    cols_to_drop = []
    
    for col in df_clean.columns:
        missing_ratio = df_clean[col].isnull().sum() / len(df_clean)
        if missing_ratio > missing_threshold:
            cols_to_drop.append(col)
    
    print(f"📉 Dropping {len(cols_to_drop)} columns with >{missing_threshold*100}% missing values")
    df_clean = df_clean.drop(columns=cols_to_drop)
    
    # Handle specific important columns
    if 'abstract' in df_clean.columns:
        # Keep only rows with abstracts for meaningful analysis
        initial_count = len(df_clean)
        df_clean = df_clean[df_clean['abstract'].notna()]
        print(f"📄 Keeping {len(df_clean)}/{initial_count} rows with abstracts")
    
    # Prepare date columns
    print("\n📅 Preparing Date Columns...")
    if 'publish_time' in df_clean.columns:
        # Convert to datetime
        df_clean['publish_time'] = pd.to_datetime(df_clean['publish_time'], errors='coerce')
        
        # Extract year
        df_clean['publication_year'] = df_clean['publish_time'].dt.year
        
        print(f"📊 Publication years range: {df_clean['publication_year'].min()} - {df_clean['publication_year'].max()}")
    
    # Create new columns for analysis
    print("\n✨ Creating New Features...")
    
    if 'title' in df_clean.columns:
        df_clean['title_word_count'] = df_clean['title'].apply(
            lambda x: len(str(x).split()) if pd.notna(x) else 0
        )
    
    if 'abstract' in df_clean.columns:
        df_clean['abstract_word_count'] = df_clean['abstract'].apply(
            lambda x: len(str(x).split()) if pd.notna(x) else 0
        )
    
    print(f"✅ Data cleaning completed! Clean dataset shape: {df_clean.shape}")
    
    return df_clean

# Part 3: Data Analysis and Visualization
def perform_analysis_and_visualization(df_clean):
    """Perform analysis and create visualizations"""
    print("\n📊 PART 3: DATA ANALYSIS AND VISUALIZATION")
    print("-" * 50)
    
    # Create visualizations directory
    import os
    os.makedirs('visualizations', exist_ok=True)
    
    # 1. Publications over time
    print("\n📈 Analysis 1: Publications Over Time")
    if 'publication_year' in df_clean.columns:
        yearly_counts = df_clean['publication_year'].value_counts().sort_index()
        
        plt.figure(figsize=(12, 6))
        plt.bar(yearly_counts.index, yearly_counts.values, color='skyblue', edgecolor='black')
        plt.title('Number of COVID-19 Research Publications by Year', fontsize=14, fontweight='bold')
        plt.xlabel('Publication Year')
        plt.ylabel('Number of Publications')
        plt.grid(axis='y', alpha=0.3)
        plt.xticks(rotation=45)
        
        # Add value labels on bars
        for i, v in enumerate(yearly_counts.values):
            plt.text(yearly_counts.index[i], v + 10, str(v), ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('visualizations/publications_by_year.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    # 2. Top journals
    print("\n📚 Analysis 2: Top Publishing Journals")
    if 'journal' in df_clean.columns:
        top_journals = df_clean['journal'].value_counts().head(15)
        
        plt.figure(figsize=(12, 8))
        top_journals.sort_values().plot(kind='barh', color='lightcoral')
        plt.title('Top 15 Journals Publishing COVID-19 Research', fontsize=14, fontweight='bold')
        plt.xlabel('Number of Publications')
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig('visualizations/top_journals.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    # 3. Word frequency in titles
    print("\n🔤 Analysis 3: Word Frequency in Titles")
    if 'title' in df_clean.columns:
        # Combine all titles
        all_titles = ' '.join(df_clean['title'].dropna().astype(str))
        
        # Clean and tokenize
        words = re.findall(r'\b[a-zA-Z]{4,}\b', all_titles.lower())
        
        # Remove common stop words
        stop_words = {'study', 'research', 'using', 'based', 'analysis', 'effect', 
                     'clinical', 'patients', 'covid', 'coronavirus', 'sars', 'cov'}
        filtered_words = [word for word in words if word not in stop_words]
        
        # Get top 20 words
        word_freq = Counter(filtered_words).most_common(20)
        
        # Create bar chart
        words, counts = zip(*word_freq)
        
        plt.figure(figsize=(12, 8))
        plt.barh(words, counts, color='lightgreen')
        plt.title('Top 20 Most Frequent Words in Paper Titles', fontsize=14, fontweight='bold')
        plt.xlabel('Frequency')
        plt.gca().invert_yaxis()
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig('visualizations/title_word_frequency.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    # 4. Word cloud
    print("\n☁️ Analysis 4: Title Word Cloud")
    if 'title' in df_clean.columns:
        text = ' '.join(df_clean['title'].dropna().astype(str))
        
        wordcloud = WordCloud(
            width=800, 
            height=400, 
            background_color='white',
            max_words=100,
            colormap='viridis'
        ).generate(text)
        
        plt.figure(figsize=(12, 6))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title('Word Cloud of Paper Titles', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('visualizations/title_wordcloud.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    # 5. Distribution of paper counts by source
    print("\n📦 Analysis 5: Papers by Source")
    if 'source_x' in df_clean.columns:
        source_counts = df_clean['source_x'].value_counts().head(10)
        
        plt.figure(figsize=(10, 6))
        source_counts.plot(kind='pie', autopct='%1.1f%%', startangle=90)
        plt.title('Distribution of Papers by Source (Top 10)', fontsize=14, fontweight='bold')
        plt.ylabel('')
        plt.tight_layout()
        plt.savefig('visualizations/papers_by_source.png', dpi=300, bbox_inches='tight')
        plt.show()

def generate_summary_report(df_clean):
    """Generate a summary report of findings"""
    print("\n📋 PART 4: SUMMARY REPORT")
    print("-" * 40)
    
    print("🎯 KEY FINDINGS:")
    print(f"• Total papers analyzed: {len(df_clean):,}")
    
    if 'publication_year' in df_clean.columns:
        year_range = df_clean['publication_year'].dropna()
        print(f"• Publication years: {int(year_range.min())} - {int(year_range.max())}")
        most_prolific_year = df_clean['publication_year'].value_counts().idxmax()
        print(f"• Most prolific year: {most_prolific_year}")
    
    if 'journal' in df_clean.columns:
        top_journal = df_clean['journal'].value_counts().index[0]
        top_journal_count = df_clean['journal'].value_counts().iloc[0]
        print(f"• Top journal: {top_journal} ({top_journal_count} papers)")
    
    if 'title_word_count' in df_clean.columns:
        avg_title_length = df_clean['title_word_count'].mean()
        print(f"• Average title length: {avg_title_length:.1f} words")
    
    print("\n📊 Visualizations saved in '/visualizations/' folder")
    print("🚀 Run 'streamlit run streamlit_app.py' to launch the interactive app")

def main():
    """Main function to run the complete analysis"""
    try:
        # Part 1: Load and explore
        df = load_and_explore_data()
        if df is None:
            return
        
        basic_data_exploration(df)
        
        # Part 2: Clean and prepare
        df_clean = clean_and_prepare_data(df)
        
        # Part 3: Analyze and visualize
        perform_analysis_and_visualization(df_clean)
        
        # Generate summary
        generate_summary_report(df_clean)
        
        # Save cleaned data for Streamlit app
        df_clean.to_csv('cleaned_metadata.csv', index=False)
        print("\n💾 Cleaned data saved as 'cleaned_metadata.csv'")
        
        print("\n🎉 ANALYSIS COMPLETED SUCCESSFULLY!")
        
    except Exception as e:
        print(f"❌ An error occurred: {e}")
        import traceback
        print(traceback.format_exc())

if __name__ == "__main__":
    main()