import pickle
import streamlit as st

st.set_page_config(page_title="Book Recommender", page_icon="📚")

@st.cache_resource
def load():
    with open("book_model.pkl", "rb") as f:
        return pickle.load(f)

d = load()
titles, matrix, model = d["titles"], d["matrix"], d["model"]

st.title("📚 Book Recommendation System")
st.write("Pick a book you liked and get 5 similar books.")

choice = st.selectbox("Choose a book", sorted(titles))

if st.button("Recommend"):
    idx = titles.index(choice)
    _, indices = model.kneighbors(matrix[idx], n_neighbors=6)
    st.subheader("You might also like:")
    for i in indices[0][1:]:
        st.write("•", titles[i])
