# Movie Recommendation System

A content and popularity-based movie recommendation system that suggests similar movies based on movie features including genres, keywords, tagline, cast, and director using cosine similarity and TF-IDF vectorization.

## Overview

This project implements a machine learning-based movie recommendation system that analyzes movie content features to provide personalized movie suggestions. The system uses natural language processing techniques to understand movie characteristics and recommends similar movies based on content similarity.

## Features

- **Content-Based Filtering**: Recommends movies based on movie content features
- **TF-IDF Vectorization**: Converts text features into numerical vectors
- **Cosine Similarity**: Calculates similarity between movies
- **Fuzzy String Matching**: Handles user input variations and typos
- **Top-N Recommendations**: Returns the most similar movies

## Dataset

The system uses a comprehensive movie dataset (`movies.csv`) containing 4,803 movies with 24 features including:
- **Genres**: Movie categories (Action, Comedy, Drama, etc.)
- **Keywords**: Descriptive tags and themes
- **Tagline**: Movie taglines and slogans
- **Cast**: Main actors and actresses
- **Director**: Movie directors
- Additional metadata (budget, revenue, ratings, etc.)

## Technical Implementation

### Data Preprocessing
- Missing values are replaced with empty strings
- Selected features are combined into a single text representation
- Text data is cleaned and normalized

### Feature Engineering
- **TF-IDF Vectorization**: Converts combined text features into numerical vectors
- **Feature Selection**: Uses genres, keywords, tagline, cast, and director
- **Dimensionality**: Creates a sparse matrix of 4,803 × 17,318 features

### Similarity Calculation
- **Cosine Similarity**: Measures similarity between movie feature vectors
- **Similarity Matrix**: 4,803 × 4,803 matrix storing all pairwise similarities
- **Ranking**: Movies are ranked by similarity score in descending order

### Recommendation Process
1. User inputs a movie name
2. System finds the closest match using fuzzy string matching
3. Retrieves the movie's feature vector
4. Calculates cosine similarity with all other movies
5. Returns top 29 most similar movies

## Dependencies

```python
import numpy as np
import pandas as pd
import difflib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
```

## Usage

1. **Load the dataset**: Ensure `movies.csv` is in the correct path
2. **Run the notebook**: Execute all cells in `movie recoomendation system .ipynb`
3. **Input movie name**: Enter a movie title when prompted
4. **Get recommendations**: Receive a list of 29 similar movies

### Example Output
```
Enter the movie name: iron man

People also watch this:
1. Iron Man
2. Iron Man 2
3. Iron Man 3
4. Avengers: Age of Ultron
5. The Avengers
...
```

## Algorithm Performance

- **Dataset Size**: 4,803 movies
- **Feature Space**: 17,318 unique features
- **Sparse Matrix**: 124,266 stored elements
- **Recommendation Speed**: Real-time similarity calculation
- **Accuracy**: Content-based matching with fuzzy string handling

## Project Structure

```
Movie-Recommendation-System/
├── README.md
├── movie recoomendation system .ipynb    # Main implementation
├── movies.csv                           # Movie dataset
└── .git/                               # Git repository
```

## Future Enhancements

- **Hybrid Filtering**: Combine content-based with collaborative filtering
- **User Profiling**: Implement user preference learning
- **Deep Learning**: Use neural networks for better feature extraction
- **Real-time Updates**: Dynamic dataset updates
- **Web Interface**: Deploy as a web application
- **Performance Optimization**: Implement approximate similarity search

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

This project is open source and available under the MIT License.