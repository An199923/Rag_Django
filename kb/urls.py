from django.urls import path

from . import views

urlpatterns = [
    path("", views.chat, name="chat"),
    path("ask/", views.ask, name="ask"),
    path("documents/", views.documents, name="documents"),
]
